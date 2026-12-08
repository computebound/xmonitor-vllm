"""Out-of-tree vLLM V1 Plugin for `x_monitor` Read-Only Internal-State Telemetry.

Provides full zero-file-edit parity with `sglang_plugin.py`:
  - Native vLLM plugin registration via `[project.entry-points."vllm.general_plugins"]`
    (automatically loaded by vLLM in API server, EngineCore, and Worker subprocesses).
  - Also supports zero-install runtime loading via `xmonitor-vllm serve`
    (`XMONITOR_VLLM_AUTOLOAD=1` via `xmonitor/serving/_autoload/sitecustomize.py`).
  - Zero files modified inside `site-packages/vllm`.
  - Exact CLI flag parity with `xmonitor-sglang`:
      --enable-xmonitor
      --xmonitor-checkpoint <path.pt>
      --xmonitor-method <auto|...>
      --xmonitor-layers <csv>
      --xmonitor-stream-interval <int>
      --xmonitor-abort-probe <str>
  - Exact OpenAI wire-format parity with SGLang:
      * Non-streaming `/v1/chat/completions` and `/v1/completions`: attaches `response.x_monitor`
      * Streaming SSE `/v1/chat/completions` and `/v1/completions`: emits
        `ChatCompletionStreamResponse(choices=[], x_monitor=...)` frames both mid-generation
        (`event_type="stream_update"`) and right before `data: [DONE]` (`event_type="final"`).
      * Compatible out-of-the-box with `xmonitor.serving.guard_proxy` (`progressive` & `buffered`),
        OpenCode, and Pi!
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, AsyncIterator, Dict, Optional

from xmonitor.monitor import (
    describe_monitor,
    describe_monitor_from_spec,
    extract_steering_vectors,
    filter_xmonitor_payload,
    load_monitor,
    parse_xsteer_request_spec,
)

from .runtime import (
    VLLMXMonitorRuntime,
    XMonitorVLLMConfig,
    compute_isolated_vllm_cache_root,
    get_active_vllm_runtime,
)

logger = logging.getLogger(__name__)

_APPLIED = False
_KV_CARRIER_KEY = "__x_monitor__"

_XMONITOR_ARG_DEFAULTS: Dict[str, Any] = {
    "enable_xmonitor": False,
    "xmonitor_checkpoint": None,
    "xmonitor_method": "auto",
    "xmonitor_layers": None,
    "xmonitor_stream_interval": 0,
    "xmonitor_abort_probe": None,
}


def register_plugin() -> None:
    """Entry point for `[project.entry-points."vllm.general_plugins"]`."""
    apply_runtime_plugin()


def _propagate_args_to_env(args: Any) -> None:
    """Propagate parsed CLI x_monitor flags to os.environ so spawned EngineCore/Worker inherit them."""
    enabled = bool(getattr(args, "enable_xmonitor", False))
    raw_ckpt = getattr(args, "xmonitor_checkpoint", None)
    if isinstance(raw_ckpt, (list, tuple)):
        ckpt = ",".join(str(x) for x in raw_ckpt if x) or None
    else:
        ckpt = raw_ckpt
    if not enabled and not ckpt:
        return
    cfg = XMonitorVLLMConfig(
        enabled=True if (enabled or ckpt) else False,
        checkpoint=ckpt,
        method=str(getattr(args, "xmonitor_method", "auto") or "auto"),
        layers=getattr(args, "xmonitor_layers", None),
        stream_interval=int(getattr(args, "xmonitor_stream_interval", 0) or 0),
        abort_probe=getattr(args, "xmonitor_abort_probe", None),
    )
    for k, v in cfg.to_env_dict().items():
        os.environ[k] = v
    os.environ["VLLM_CACHE_ROOT"] = compute_isolated_vllm_cache_root(cfg)


def _add_xmonitor_cli_flags(parser: Any) -> None:
    existing = set(getattr(parser, "_option_string_actions", {}).keys())
    if "--enable-xmonitor" not in existing:
        parser.add_argument(
            "--enable-xmonitor",
            action="store_true",
            default=False,
            help="Enable inline read-only x_monitor hidden-state telemetry.",
        )
    if "--xmonitor-checkpoint" not in existing:
        parser.add_argument(
            "--xmonitor-checkpoint",
            "--xmonitor",
            dest="xmonitor_checkpoint",
            action="append",
            default=None,
            help="Monitor checkpoint (.pt) or module:Class[@weights.pt]. Repeat flag or comma-separate for multiple independent monitors.",
        )
    if "--xmonitor-method" not in existing:
        parser.add_argument(
            "--xmonitor-method",
            type=str,
            default="auto",
            help="Monitor method key inside xmonitor bundle (or auto).",
        )
    if "--xmonitor-layers" not in existing:
        parser.add_argument(
            "--xmonitor-layers",
            type=str,
            default=None,
            help="Comma-separated layer indices to tap (e.g. 15,31,39,47,63).",
        )
    if "--xmonitor-stream-interval" not in existing:
        parser.add_argument(
            "--xmonitor-stream-interval",
            type=int,
            default=0,
            help="Emit live mid-generation x_monitor SSE updates every N decode tokens (0 = final only).",
        )
    if "--xmonitor-abort-probe" not in existing:
        parser.add_argument(
            "--xmonitor-abort-probe",
            type=str,
            default=None,
            help="Optional probe name that triggers abort_triggered flag when crossing tau_alert.",
        )


def _patch_engine_args(arg_utils_mod: Any) -> None:
    EngineArgs = getattr(arg_utils_mod, "EngineArgs", None)
    AsyncEngineArgs = getattr(arg_utils_mod, "AsyncEngineArgs", None)

    if EngineArgs is not None and not getattr(EngineArgs, "_xmonitor_vllm_args_patched", False):
        _orig_add = (
            EngineArgs.add_cli_args.__func__
            if hasattr(EngineArgs.add_cli_args, "__func__")
            else EngineArgs.add_cli_args
        )

        @staticmethod
        def _wrapped_engine_add_cli(parser):
            parser = _orig_add(parser)
            _add_xmonitor_cli_flags(parser)
            return parser

        EngineArgs.add_cli_args = _wrapped_engine_add_cli

        if hasattr(EngineArgs, "from_cli_args"):
            _orig_from_cli = (
                EngineArgs.from_cli_args.__func__
                if hasattr(EngineArgs.from_cli_args, "__func__")
                else EngineArgs.from_cli_args
            )

            @classmethod
            def _wrapped_engine_from_cli(cls, args):
                _propagate_args_to_env(args)
                return _orig_from_cli(cls, args)

            EngineArgs.from_cli_args = _wrapped_engine_from_cli

        EngineArgs._xmonitor_vllm_args_patched = True

    if AsyncEngineArgs is not None and not getattr(AsyncEngineArgs, "_xmonitor_vllm_args_patched", False):
        if hasattr(AsyncEngineArgs, "from_cli_args"):
            _orig_async_from_cli = (
                AsyncEngineArgs.from_cli_args.__func__
                if hasattr(AsyncEngineArgs.from_cli_args, "__func__")
                else AsyncEngineArgs.from_cli_args
            )

            @classmethod
            def _wrapped_async_from_cli(cls, args):
                _propagate_args_to_env(args)
                return _orig_async_from_cli(cls, args)

            AsyncEngineArgs.from_cli_args = _wrapped_async_from_cli

        AsyncEngineArgs._xmonitor_vllm_args_patched = True


def _patch_protocol_model(
    cls: Any,
    *,
    field_name: str = "x_monitor",
    field_type: Any = Optional[Dict[str, Any]],
) -> None:
    """Add an optional field to a Pydantic v2 model and omit it from output when None."""
    flag = f"_xmonitor_proto_patched_{field_name}"
    if cls is None or getattr(cls, flag, False):
        return
    if field_name in getattr(cls, "model_fields", {}):
        setattr(cls, flag, True)
        return

    from pydantic.fields import FieldInfo

    ann = getattr(cls, "__annotations__", None)
    if ann is None:
        ann = {}
        cls.__annotations__ = ann
    ann[field_name] = field_type
    cls.model_fields[field_name] = FieldInfo.from_annotated_attribute(field_type, None)

    # Preserve strict OpenAI wire compatibility by omitting the field when None.
    orig_dump = cls.model_dump
    orig_dump_json = cls.model_dump_json

    def _wrapped_model_dump(self, *args, **kwargs):
        data = orig_dump(self, *args, **kwargs)
        if getattr(self, field_name, None) is None and isinstance(data, dict):
            data.pop(field_name, None)
        return data

    def _wrapped_model_dump_json(self, *args, **kwargs):
        if getattr(self, field_name, None) is None:
            exc = kwargs.get("exclude")
            if exc is None:
                kwargs = {**kwargs, "exclude": {field_name}}
            elif isinstance(exc, set):
                kwargs = {**kwargs, "exclude": exc | {field_name}}
        return orig_dump_json(self, *args, **kwargs)

    cls.model_dump = _wrapped_model_dump
    cls.model_dump_json = _wrapped_model_dump_json
    cls.model_rebuild(force=True)
    setattr(cls, flag, True)


def _get_request_xmonitor_opt(request: Any) -> Any:
    if request is None:
        return None
    val = getattr(request, "x_monitor", None)
    if val is not None:
        return val
    extra = getattr(request, "model_extra", None)
    if isinstance(extra, dict) and "x_monitor" in extra:
        return extra["x_monitor"]
    return None


def _get_request_xsteer_opt(request: Any) -> Dict[str, float]:
    if request is None:
        return {}
    raw = getattr(request, "x_steer", None)
    if raw is None:
        extra = getattr(request, "model_extra", None)
        if isinstance(extra, dict) and "x_steer" in extra:
            raw = extra["x_steer"]
    if raw is None:
        return {}
    return parse_xsteer_request_spec(raw)


def _patch_request_to_sampling_params(req_cls: Any) -> None:
    """Propagate per-request `x_steer` and `x_monitor: false` into `SamplingParams.extra_args`."""
    if req_cls is None or getattr(req_cls, "_xmonitor_sp_patched", False):
        return
    if not hasattr(req_cls, "to_sampling_params"):
        return
    _orig_to_sp = req_cls.to_sampling_params

    def _wrapped_to_sampling_params(self, *args, **kwargs):
        sp = _orig_to_sp(self, *args, **kwargs)
        xm_opt = _get_request_xmonitor_opt(self)
        steer_spec = _get_request_xsteer_opt(self)
        if xm_opt is False or steer_spec:
            existing = getattr(sp, "extra_args", None)
            merged = dict(existing) if isinstance(existing, dict) else {}
            if xm_opt is False:
                merged["__x_monitor_disabled__"] = True
            if steer_spec:
                merged["__x_steer__"] = steer_spec
                # Salt prefix cache key when steering is active so unsteered KV cache stays uncontaminated
                if hasattr(self, "cache_salt"):
                    salt_sig = ",".join(f"{k}={v:.4f}" for k, v in sorted(steer_spec.items()))
                    prev_salt = getattr(self, "cache_salt", None) or ""
                    tag = f"xsteer:{salt_sig}"
                    if tag not in prev_salt:
                        try:
                            self.cache_salt = f"{prev_salt}|{tag}" if prev_salt else tag
                        except Exception:
                            pass
            try:
                sp.extra_args = merged
            except Exception:
                pass
        return sp

    req_cls.to_sampling_params = _wrapped_to_sampling_params
    req_cls._xmonitor_sp_patched = True


_SPEC_STEER_CACHE: Dict[str, list[str]] = {}


def _get_current_monitors_description() -> Optional[Dict[str, Any]]:
    rt = get_active_vllm_runtime()
    if rt is not None:
        return rt.describe_monitors()
    cfg = XMonitorVLLMConfig.from_env()
    if not cfg.enabled:
        return None
    desc = dict(describe_monitor_from_spec(cfg.checkpoint, layers=cfg.layers, method=cfg.method))
    if "steerable_monitors" not in desc and cfg.checkpoint:
        ck = str(cfg.checkpoint)
        cached = _SPEC_STEER_CACHE.get(ck)
        if cached is None:
            try:
                mon, _layers, _m = load_monitor(ck, device="cpu", method=cfg.method)
                cached = sorted(extract_steering_vectors(mon).keys())
            except Exception:
                cached = []
            _SPEC_STEER_CACHE[ck] = cached
        desc["steerable_monitors"] = list(cached)
    return desc


def _patch_openai_models(models_mod: Any, proto_mod: Any) -> None:
    if proto_mod is not None:
        _patch_protocol_model(
            getattr(proto_mod, "ModelCard", None),
            field_name="x_monitors",
            field_type=Optional[Dict[str, Any]],
        )

    ServingModels = getattr(models_mod, "OpenAIServingModels", None) if models_mod is not None else None
    if ServingModels is None or getattr(ServingModels, "_xmonitor_vllm_wrapped", False):
        return

    if hasattr(ServingModels, "show_available_models"):
        _orig_show = ServingModels.show_available_models

        async def _wrapped_show_available_models(self, *args, **kwargs):
            resp = await _orig_show(self, *args, **kwargs)
            desc = _get_current_monitors_description()
            if desc is not None and resp is not None:
                for card in getattr(resp, "data", None) or ():
                    try:
                        setattr(card, "x_monitors", desc)
                    except Exception:
                        pass
            return resp

        ServingModels.show_available_models = _wrapped_show_available_models

    ServingModels._xmonitor_vllm_wrapped = True


def _pop_xmonitor_from_request_output(req_output: Any) -> Optional[Dict[str, Any]]:
    """Extract and remove hidden `__x_monitor__` carrier from `RequestOutput.kv_transfer_params`."""
    kv = getattr(req_output, "kv_transfer_params", None)
    if not isinstance(kv, dict) or _KV_CARRIER_KEY not in kv:
        return None
    kv_copy = dict(kv)
    payload = kv_copy.pop(_KV_CARRIER_KEY, None)
    try:
        req_output.kv_transfer_params = kv_copy if kv_copy else None
    except Exception:
        pass
    return payload if isinstance(payload, dict) else None


def _attach_xmonitor_to_engine_core_output(eco: Any, payload: Dict[str, Any]) -> None:
    """Attach `payload` onto `EngineCoreOutput.kv_transfer_params` so it crosses ZMQ/msgspec cleanly."""
    existing = getattr(eco, "kv_transfer_params", None)
    if isinstance(existing, dict):
        merged = dict(existing)
        merged[_KV_CARRIER_KEY] = payload
        eco.kv_transfer_params = merged
    else:
        eco.kv_transfer_params = {_KV_CARRIER_KEY: payload}


def _make_xmonitor_sse_chunk(
    chunk_cls: Any,
    *,
    request_id: str,
    model_name: str,
    payload: Dict[str, Any],
    object_type: str = "chat.completion.chunk",
) -> str:
    kwargs: Dict[str, Any] = {
        "id": request_id or f"chatcmpl-xmonitor-{int(time.time())}",
        "created": int(time.time()),
        "choices": [],
        "model": model_name or "",
        "x_monitor": payload,
    }
    if "object" in getattr(chunk_cls, "model_fields", {}):
        kwargs["object"] = object_type
    xm_chunk = chunk_cls(**kwargs)
    return f"data: {xm_chunk.model_dump_json(exclude_unset=False, exclude_none=True)}\n\n"


def _patch_gpu_model_runner(gmr_mod: Any) -> None:
    GPUModelRunner = getattr(gmr_mod, "GPUModelRunner", None)
    if GPUModelRunner is None or getattr(GPUModelRunner, "_xmonitor_vllm_wrapped", False):
        return

    _orig_load_model = GPUModelRunner.load_model
    _orig_execute_model = GPUModelRunner.execute_model
    _orig_prepare_inputs = getattr(GPUModelRunner, "_prepare_inputs", None)

    def _wrapped_load_model(self, *args, **kwargs):
        res = _orig_load_model(self, *args, **kwargs)
        if getattr(self, "xmonitor_runtime", None) is None:
            cfg = XMonitorVLLMConfig.from_env()
            if cfg.enabled:
                tp_rank = 0
                try:
                    from vllm.distributed import get_tensor_model_parallel_rank
                    tp_rank = int(get_tensor_model_parallel_rank())
                except Exception:
                    tp_rank = 0

                sched_cfg = getattr(self, "scheduler_config", None)
                max_toks = int(getattr(sched_cfg, "max_num_batched_tokens", 8192) or 8192)
                m_cfg = getattr(self, "model_config", None)
                d_model = None
                if m_cfg is not None:
                    get_h = getattr(m_cfg, "get_hidden_size", None)
                    if callable(get_h):
                        try:
                            d_model = int(get_h())
                        except Exception:
                            d_model = None

                self.xmonitor_runtime = VLLMXMonitorRuntime.from_config(
                    self.model,
                    cfg,
                    device=getattr(self, "device", "cuda:0"),
                    max_num_batched_tokens=max_toks,
                    tp_rank=tp_rank,
                    d_model=d_model,
                )
                if self.xmonitor_runtime is not None:
                    p_cfg = getattr(self, "parallel_config", None)
                    tp_size = int(getattr(p_cfg, "tensor_parallel_size", 1) or 1) if p_cfg is not None else 1
                    dist_be = str(getattr(p_cfg, "distributed_executor_backend", "") or "") if p_cfg is not None else ""
                    self.xmonitor_runtime._multiproc_mode = tp_size > 1 or dist_be == "mp"
        return res

    if callable(_orig_prepare_inputs):
        def _wrapped_prepare_inputs(self, *args, **kwargs):
            rt: Optional[VLLMXMonitorRuntime] = getattr(self, "xmonitor_runtime", None)
            if rt is not None and rt.has_steering_vectors:
                sched_out = getattr(self, "_xmonitor_cur_sched_out", None)
                ib = getattr(self, "input_batch", None)
                if sched_out is not None and ib is not None:
                    num_reqs = int(getattr(ib, "num_reqs", 0) or 0)
                    req_ids = list(ib.req_ids[:num_reqs])
                    num_sched_map = getattr(sched_out, "num_scheduled_tokens", None) or {}
                    tokens = [int(num_sched_map.get(rid, 0)) for rid in req_ids]
                    reqs_map = getattr(self, "requests", None) or {}
                    steer_specs: Dict[str, Any] = {}
                    for rid in req_ids:
                        st = reqs_map.get(rid)
                        sp = getattr(st, "sampling_params", None) if st is not None else None
                        ea = getattr(sp, "extra_args", None) if sp is not None else None
                        if isinstance(ea, dict) and "__x_steer__" in ea:
                            steer_specs[rid] = ea["__x_steer__"]
                    rt.prepare_step_steering(
                        req_ids=req_ids,
                        num_scheduled_tokens=tokens,
                        steer_specs_by_req=steer_specs,
                    )
            return _orig_prepare_inputs(self, *args, **kwargs)

        GPUModelRunner._prepare_inputs = _wrapped_prepare_inputs

    def _wrapped_execute_model(self, scheduler_output, *args, **kwargs):
        rt: Optional[VLLMXMonitorRuntime] = getattr(self, "xmonitor_runtime", None)
        if rt is not None:
            tot = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
            if tot > 0:
                rt._ensure_capture_capacity(tot)

        self._xmonitor_cur_sched_out = scheduler_output
        try:
            res = _orig_execute_model(self, scheduler_output, *args, **kwargs)
        finally:
            self._xmonitor_cur_sched_out = None

        if rt is not None:
            finished_ids = getattr(scheduler_output, "finished_req_ids", None)
            tot = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
            if tot <= 0:
                if finished_ids:
                    for fid in finished_ids:
                        rt.release_request(fid)
                return res

            ib = getattr(self, "input_batch", None)
            if ib is not None:
                num_reqs = int(getattr(ib, "num_reqs", 0) or 0)
                req_ids = list(ib.req_ids[:num_reqs])
                num_prompt = ib.num_prompt_tokens[:num_reqs]
                num_comp_before = ib.num_computed_tokens_cpu[:num_reqs]

                reqs_map = getattr(self, "requests", None) or {}
                prompt_ids_by_req: Dict[str, Any] = {}
                disabled_reqs: set[str] = set()
                for rid in req_ids:
                    st = reqs_map.get(rid)
                    if st is not None:
                        if rid not in rt._req_prompt_ids:
                            pids = getattr(st, "prompt_token_ids", None)
                            if pids is not None:
                                prompt_ids_by_req[rid] = pids
                        sp = getattr(st, "sampling_params", None)
                        ea = getattr(sp, "extra_args", None) if sp is not None else None
                        if isinstance(ea, dict) and ea.get("__x_monitor_disabled__"):
                            disabled_reqs.add(rid)

                cg_used = False
                ems = getattr(self, "execute_model_state", None)
                cg_stats = getattr(ems, "cudagraph_stats", None) if ems is not None else None
                if cg_stats is not None:
                    rm = str(getattr(cg_stats, "runtime_mode", "NONE") or "NONE").upper()
                    cg_used = rm not in ("NONE", "")
                elif not bool(getattr(getattr(self, "model_config", None), "enforce_eager", False)):
                    comp_cfg = getattr(self, "compilation_config", None)
                    cm = str(getattr(comp_cfg, "cudagraph_mode", "NONE") or "NONE").upper()
                    cg_used = "NONE" not in cm

                rt.on_step_after_forward(
                    req_ids=req_ids,
                    num_scheduled_tokens_by_req=dict(scheduler_output.num_scheduled_tokens),
                    num_prompt_tokens_by_idx=num_prompt,
                    num_computed_before_by_idx=num_comp_before,
                    prompt_token_ids_by_req=prompt_ids_by_req,
                    finished_req_ids=finished_ids,
                    cudagraph_captured=cg_used,
                    disabled_req_ids=disabled_reqs or None,
                )
        return res

    GPUModelRunner.load_model = _wrapped_load_model
    GPUModelRunner.execute_model = _wrapped_execute_model

    # Decode-time logit stats capture (for fusion monitors) + multi-process TP>1 stream updates
    if hasattr(GPUModelRunner, "sample_tokens"):
        _orig_sample_tokens = GPUModelRunner.sample_tokens

        def _wrapped_sample_tokens(self, grammar_output, *args, **kwargs):
            rt: Optional[VLLMXMonitorRuntime] = getattr(self, "xmonitor_runtime", None)
            logits_snap = None
            req_ids_snap: Optional[list[str]] = None
            if rt is not None and rt.needs_logit_feats:
                ems = getattr(self, "execute_model_state", None)
                if ems is not None:
                    logits_snap = getattr(ems, "logits", None)
                    ib = getattr(self, "input_batch", None)
                    if ib is not None and logits_snap is not None:
                        num_reqs = int(getattr(ib, "num_reqs", 0) or 0)
                        req_ids_snap = list(ib.req_ids[:num_reqs])

            out = _orig_sample_tokens(self, grammar_output, *args, **kwargs)

            if rt is not None and out is not None:
                if logits_snap is not None and req_ids_snap:
                    sampled = getattr(out, "sampled_token_ids", None)
                    if sampled is not None:
                        rt.record_sampled_logit_feats(req_ids_snap, logits_snap, sampled)
                if getattr(rt, "_multiproc_mode", False):
                    mro = getattr(out, "model_runner_output", out)
                    req_ids = getattr(mro, "req_ids", None)
                    if req_ids:
                        snaps: Dict[str, Dict[str, Any]] = {}
                        for rid in req_ids:
                            if rt.should_emit_stream_update(rid):
                                p = rt.snapshot_request(rid)
                                if p is not None:
                                    snaps[rid] = p
                        if snaps:
                            try:
                                setattr(mro, "_xmonitor_stream_updates", snaps)
                            except Exception:
                                pass
            return out

        GPUModelRunner.sample_tokens = _wrapped_sample_tokens

    GPUModelRunner._xmonitor_vllm_wrapped = True


def _patch_gpu_worker_rpc(worker_mod: Any) -> None:
    """Attach lightweight RPC handlers onto vLLM's Worker for TP>1 MultiprocExecutor parity."""
    Worker = getattr(worker_mod, "Worker", None) if worker_mod is not None else None
    if Worker is None or getattr(Worker, "_xmonitor_rpc_patched", False):
        return

    def _xmonitor_finalize_batch(self, req_ids: list[str]) -> Dict[str, Dict[str, Any]]:
        rt = getattr(getattr(self, "model_runner", None), "xmonitor_runtime", None)
        if rt is None:
            return {}
        out: Dict[str, Dict[str, Any]] = {}
        for rid in req_ids:
            p = rt.finalize_request(rid)
            if p is not None:
                out[rid] = p
        return out

    def _xmonitor_release_requests(self, req_ids: list[str]) -> None:
        rt = getattr(getattr(self, "model_runner", None), "xmonitor_runtime", None)
        if rt is not None:
            for rid in req_ids:
                rt.release_request(rid)

    def _xmonitor_reset_prefix_cache(self) -> None:
        rt = getattr(getattr(self, "model_runner", None), "xmonitor_runtime", None)
        if rt is not None:
            rt.on_reset_prefix_cache()

    Worker.xmonitor_finalize_batch = _xmonitor_finalize_batch
    Worker.xmonitor_release_requests = _xmonitor_release_requests
    Worker.xmonitor_reset_prefix_cache = _xmonitor_reset_prefix_cache
    Worker._xmonitor_rpc_patched = True


def _patch_scheduler_and_core(sched_mod: Any, core_mod: Any) -> None:
    Scheduler = getattr(sched_mod, "Scheduler", None) if sched_mod is not None else None
    if Scheduler is not None and not getattr(Scheduler, "_xmonitor_vllm_wrapped", False):
        if hasattr(Scheduler, "update_from_output"):
            _orig_update = Scheduler.update_from_output

            def _wrapped_update_from_output(self, scheduler_output, model_runner_output, *args, **kwargs):
                engine_core_outputs = _orig_update(self, scheduler_output, model_runner_output, *args, **kwargs)
                if not isinstance(engine_core_outputs, dict):
                    return engine_core_outputs
                rt = get_active_vllm_runtime()
                mp_snaps = getattr(model_runner_output, "_xmonitor_stream_updates", None)

                for _client_idx, ecos in engine_core_outputs.items():
                    outputs = getattr(ecos, "outputs", None)
                    if not outputs:
                        continue
                    for eco in outputs:
                        rid = getattr(eco, "request_id", None)
                        if not rid:
                            continue
                        is_fin = bool(getattr(eco, "finished", False) or getattr(eco, "finish_reason", None) is not None)
                        if rt is not None:
                            if is_fin:
                                payload = rt.finalize_request(rid)
                                if payload is not None:
                                    _attach_xmonitor_to_engine_core_output(eco, payload)
                            elif rt.should_emit_stream_update(rid):
                                payload = rt.snapshot_request(rid)
                                if payload is not None:
                                    _attach_xmonitor_to_engine_core_output(eco, payload)
                        elif isinstance(mp_snaps, dict) and (not is_fin) and rid in mp_snaps:
                            _attach_xmonitor_to_engine_core_output(eco, mp_snaps[rid])
                return engine_core_outputs

            Scheduler.update_from_output = _wrapped_update_from_output

        if hasattr(Scheduler, "finish_requests"):
            _orig_finish = Scheduler.finish_requests

            def _wrapped_finish_requests(self, request_ids, finished_status, *args, **kwargs):
                res = _orig_finish(self, request_ids, finished_status, *args, **kwargs)
                rt = get_active_vllm_runtime()
                if rt is not None and request_ids:
                    ids = [request_ids] if isinstance(request_ids, str) else list(request_ids)
                    # Only release immediately for aborted/error requests; normal finished requests
                    # are finalized inside update_from_output first.
                    st_name = str(finished_status).upper()
                    if "ABORT" in st_name or "ERROR" in st_name:
                        for rid in ids:
                            rt.release_request(rid)
                return res

            Scheduler.finish_requests = _wrapped_finish_requests

        if hasattr(Scheduler, "reset_prefix_cache"):
            _orig_reset_pc = Scheduler.reset_prefix_cache

            def _wrapped_reset_prefix_cache(self, *args, **kwargs):
                res = _orig_reset_pc(self, *args, **kwargs)
                if res:
                    rt = get_active_vllm_runtime()
                    if rt is not None:
                        rt.on_reset_prefix_cache()
                return res

            Scheduler.reset_prefix_cache = _wrapped_reset_prefix_cache

        Scheduler._xmonitor_vllm_wrapped = True

    EngineCore = getattr(core_mod, "EngineCore", None) if core_mod is not None else None
    if EngineCore is not None and not getattr(EngineCore, "_xmonitor_vllm_wrapped", False):
        def _maybe_finalize_mp_outputs(engine_core_self: Any, engine_core_outputs: Any) -> None:
            if get_active_vllm_runtime() is not None or not isinstance(engine_core_outputs, dict):
                return
            if not XMonitorVLLMConfig.from_env().enabled:
                return
            fin_ecos: list[Any] = []
            fin_rids: list[str] = []
            for ecos in engine_core_outputs.values():
                for eco in getattr(ecos, "outputs", None) or ():
                    if getattr(eco, "finished", False) or getattr(eco, "finish_reason", None) is not None:
                        kv = getattr(eco, "kv_transfer_params", None)
                        if not (isinstance(kv, dict) and _KV_CARRIER_KEY in kv):
                            rid = getattr(eco, "request_id", None)
                            if rid:
                                fin_ecos.append(eco)
                                fin_rids.append(rid)
            if not fin_rids:
                return
            executor = getattr(engine_core_self, "model_executor", None)
            rpc = getattr(executor, "collective_rpc", None) if executor is not None else None
            if callable(rpc):
                try:
                    results = rpc("xmonitor_finalize_batch", args=(fin_rids,))
                    merged: Dict[str, Dict[str, Any]] = {}
                    for item in results or ():
                        if isinstance(item, dict):
                            merged.update(item)
                    for eco, rid in zip(fin_ecos, fin_rids):
                        if rid in merged:
                            _attach_xmonitor_to_engine_core_output(eco, merged[rid])
                except Exception as exc:
                    logger.debug("[xmonitor.vllm] Multiproc finalize RPC skipped: %s", exc)

        for step_method in ("step", "step_with_batch_queue"):
            if hasattr(EngineCore, step_method):
                _orig_step = getattr(EngineCore, step_method)

                def _make_step_wrap(fn):
                    def _wrapped_step(self, *args, **kwargs):
                        res = fn(self, *args, **kwargs)
                        if isinstance(res, tuple) and len(res) >= 1 and res[0] is not None:
                            _maybe_finalize_mp_outputs(self, res[0])
                        return res

                    return _wrapped_step

                setattr(EngineCore, step_method, _make_step_wrap(_orig_step))

        if hasattr(EngineCore, "abort_requests"):
            _orig_abort = EngineCore.abort_requests

            def _wrapped_abort_requests(self, request_ids, *args, **kwargs):
                res = _orig_abort(self, request_ids, *args, **kwargs)
                if request_ids:
                    rt = get_active_vllm_runtime()
                    if rt is not None:
                        for rid in request_ids:
                            rt.release_request(rid)
                    elif XMonitorVLLMConfig.from_env().enabled:
                        executor = getattr(self, "model_executor", None)
                        rpc = getattr(executor, "collective_rpc", None) if executor is not None else None
                        if callable(rpc):
                            try:
                                rpc("xmonitor_release_requests", args=(list(request_ids),))
                            except Exception:
                                pass
                return res

            EngineCore.abort_requests = _wrapped_abort_requests

        if hasattr(EngineCore, "reset_prefix_cache"):
            _orig_ec_reset = EngineCore.reset_prefix_cache

            def _wrapped_ec_reset(self, *args, **kwargs):
                res = _orig_ec_reset(self, *args, **kwargs)
                if res and get_active_vllm_runtime() is None and XMonitorVLLMConfig.from_env().enabled:
                    executor = getattr(self, "model_executor", None)
                    rpc = getattr(executor, "collective_rpc", None) if executor is not None else None
                    if callable(rpc):
                        try:
                            rpc("xmonitor_reset_prefix_cache")
                        except Exception:
                            pass
                return res

            EngineCore.reset_prefix_cache = _wrapped_ec_reset

        EngineCore._xmonitor_vllm_wrapped = True


def _patch_openai_chat(chat_mod: Any, proto_mod: Any) -> None:
    if proto_mod is not None:
        for cls_name in ("ChatCompletionResponse", "ChatCompletionStreamResponse"):
            _patch_protocol_model(getattr(proto_mod, cls_name, None))
        chat_req_cls = getattr(proto_mod, "ChatCompletionRequest", None)
        _patch_protocol_model(chat_req_cls, field_name="x_monitor", field_type=Any)
        _patch_protocol_model(chat_req_cls, field_name="x_steer", field_type=Any)
        _patch_request_to_sampling_params(chat_req_cls)

    ServingChat = getattr(chat_mod, "OpenAIServingChat", None) if chat_mod is not None else None
    if ServingChat is None or getattr(ServingChat, "_xmonitor_vllm_wrapped", False):
        return

    # 1. Non-streaming: intercept result_generator to capture final x_monitor, then attach to response
    if hasattr(ServingChat, "chat_completion_full_generator"):
        _orig_full = ServingChat.chat_completion_full_generator

        async def _wrapped_full_generator(
            self,
            request,
            result_generator: AsyncIterator[Any],
            request_id: str,
            model_name: str,
            *args,
            **kwargs,
        ):
            xm_opt = _get_request_xmonitor_opt(request)
            cap: Dict[str, Any] = {"final": None, "last": None}

            async def _intercepting_gen():
                async for res in result_generator:
                    xm = _pop_xmonitor_from_request_output(res)
                    if xm is not None:
                        cap["last"] = xm
                        if xm.get("event_type") != "stream_update":
                            cap["final"] = xm
                    yield res

            resp = await _orig_full(
                self, request, _intercepting_gen(), request_id, model_name, *args, **kwargs
            )
            xm_out = filter_xmonitor_payload(cap["final"] or cap["last"], xm_opt)
            if xm_out is not None:
                # Ensure clean kv_transfer_params without internal carrier key
                kv = getattr(resp, "kv_transfer_params", None)
                if isinstance(kv, dict) and _KV_CARRIER_KEY in kv:
                    kv2 = dict(kv)
                    kv2.pop(_KV_CARRIER_KEY, None)
                    try:
                        resp.kv_transfer_params = kv2 if kv2 else None
                    except Exception:
                        pass
                try:
                    setattr(resp, "x_monitor", xm_out)
                except Exception:
                    pass
            return resp

        ServingChat.chat_completion_full_generator = _wrapped_full_generator

    # 2. Streaming SSE: intercept result_generator, emit mid-stream updates immediately & final before [DONE]
    if hasattr(ServingChat, "chat_completion_stream_generator"):
        _orig_stream = ServingChat.chat_completion_stream_generator
        chunk_cls = getattr(proto_mod, "ChatCompletionStreamResponse", None) if proto_mod is not None else None

        async def _wrapped_stream_generator(
            self,
            request,
            result_generator: AsyncIterator[Any],
            request_id: str,
            model_name: str,
            *args,
            **kwargs,
        ):
            xm_opt = _get_request_xmonitor_opt(request)
            cap: Dict[str, Any] = {"final": None, "last": None, "pending": []}

            async def _intercepting_gen():
                async for res in result_generator:
                    xm = _pop_xmonitor_from_request_output(res)
                    if xm is not None:
                        cap["last"] = xm
                        if xm.get("event_type") == "stream_update":
                            cap["pending"].append(xm)
                        else:
                            cap["final"] = xm
                    yield res

            emitted_final = False
            async for chunk in _orig_stream(
                self, request, _intercepting_gen(), request_id, model_name, *args, **kwargs
            ):
                if chunk_cls is not None and cap["pending"]:
                    while cap["pending"]:
                        upd = filter_xmonitor_payload(cap["pending"].pop(0), xm_opt)
                        if upd is not None:
                            yield _make_xmonitor_sse_chunk(
                                chunk_cls,
                                request_id=request_id,
                                model_name=model_name,
                                payload=upd,
                                object_type="chat.completion.chunk",
                            )

                if isinstance(chunk, str) and chunk.strip() == "data: [DONE]":
                    xm_final = filter_xmonitor_payload(cap["final"] or cap["last"], xm_opt)
                    if not emitted_final and xm_final is not None and chunk_cls is not None:
                        if xm_final.get("event_type") == "stream_update":
                            xm_final = {**xm_final, "event_type": "final"}
                        yield _make_xmonitor_sse_chunk(
                            chunk_cls,
                            request_id=request_id,
                            model_name=model_name,
                            payload=xm_final,
                            object_type="chat.completion.chunk",
                        )
                        emitted_final = True
                    yield chunk
                else:
                    yield chunk

            xm_final = filter_xmonitor_payload(cap["final"] or cap["last"], xm_opt)
            if not emitted_final and xm_final is not None and chunk_cls is not None:
                if xm_final.get("event_type") == "stream_update":
                    xm_final = {**xm_final, "event_type": "final"}
                yield _make_xmonitor_sse_chunk(
                    chunk_cls,
                    request_id=request_id,
                    model_name=model_name,
                    payload=xm_final,
                    object_type="chat.completion.chunk",
                )

        ServingChat.chat_completion_stream_generator = _wrapped_stream_generator

    ServingChat._xmonitor_vllm_wrapped = True


def _patch_openai_completion(comp_mod: Any, proto_mod: Any) -> None:
    if proto_mod is not None:
        for cls_name in ("CompletionResponse", "CompletionStreamResponse"):
            _patch_protocol_model(getattr(proto_mod, cls_name, None))
        comp_req_cls = getattr(proto_mod, "CompletionRequest", None)
        _patch_protocol_model(comp_req_cls, field_name="x_monitor", field_type=Any)
        _patch_protocol_model(comp_req_cls, field_name="x_steer", field_type=Any)
        _patch_request_to_sampling_params(comp_req_cls)

    ServingComp = getattr(comp_mod, "OpenAIServingCompletion", None) if comp_mod is not None else None
    if ServingComp is None or getattr(ServingComp, "_xmonitor_vllm_wrapped", False):
        return

    if hasattr(ServingComp, "request_output_to_completion_response"):
        _orig_to_resp = ServingComp.request_output_to_completion_response

        def _wrapped_to_resp(self, final_res_batch, *args, **kwargs):
            xm_found = None
            for res in final_res_batch or ():
                xm = _pop_xmonitor_from_request_output(res)
                if xm is not None and xm_found is None:
                    xm_found = xm
            req = args[0] if args else kwargs.get("request")
            xm_opt = _get_request_xmonitor_opt(req)
            resp = _orig_to_resp(self, final_res_batch, *args, **kwargs)
            xm_out = filter_xmonitor_payload(xm_found, xm_opt)
            if xm_out is not None:
                try:
                    setattr(resp, "x_monitor", xm_out)
                except Exception:
                    pass
            return resp

        ServingComp.request_output_to_completion_response = _wrapped_to_resp

    if hasattr(ServingComp, "completion_stream_generator"):
        _orig_cstream = ServingComp.completion_stream_generator
        chunk_cls = getattr(proto_mod, "CompletionStreamResponse", None) if proto_mod is not None else None

        async def _wrapped_cstream(self, request, result_generator, request_id, created_time, model_name, *args, **kwargs):
            xm_opt = _get_request_xmonitor_opt(request)
            cap: Dict[str, Any] = {"final": None, "last": None, "pending": []}

            async def _intercepting_gen():
                async for idx_and_res in result_generator:
                    # completion_stream_generator receives merged `(prompt_idx, RequestOutput)` tuples
                    res = idx_and_res[1] if isinstance(idx_and_res, tuple) and len(idx_and_res) >= 2 else idx_and_res
                    xm = _pop_xmonitor_from_request_output(res)
                    if xm is not None:
                        cap["last"] = xm
                        if xm.get("event_type") == "stream_update":
                            cap["pending"].append(xm)
                        else:
                            cap["final"] = xm
                    yield idx_and_res

            emitted_final = False
            async for chunk in _orig_cstream(
                self, request, _intercepting_gen(), request_id, created_time, model_name, *args, **kwargs
            ):
                if chunk_cls is not None and cap["pending"]:
                    while cap["pending"]:
                        upd = filter_xmonitor_payload(cap["pending"].pop(0), xm_opt)
                        if upd is not None:
                            yield _make_xmonitor_sse_chunk(
                                chunk_cls,
                                request_id=request_id,
                                model_name=model_name,
                                payload=upd,
                                object_type="text_completion",
                            )
                if isinstance(chunk, str) and chunk.strip() == "data: [DONE]":
                    xm_final = filter_xmonitor_payload(cap["final"] or cap["last"], xm_opt)
                    if not emitted_final and xm_final is not None and chunk_cls is not None:
                        if xm_final.get("event_type") == "stream_update":
                            xm_final = {**xm_final, "event_type": "final"}
                        yield _make_xmonitor_sse_chunk(
                            chunk_cls,
                            request_id=request_id,
                            model_name=model_name,
                            payload=xm_final,
                            object_type="text_completion",
                        )
                        emitted_final = True
                    yield chunk
                else:
                    yield chunk

        ServingComp.completion_stream_generator = _wrapped_cstream

    ServingComp._xmonitor_vllm_wrapped = True


def _import_optional(modname: str) -> Any:
    try:
        return __import__(modname, fromlist=["*"])
    except Exception:
        return None


def apply_runtime_plugin() -> bool:
    """Idempotently attach `x_monitor` hooks in-memory onto an installed vanilla vLLM V1 runtime.

    Zero files on disk are modified. Safe to call in every vLLM subprocess (API server,
    EngineCore, GPU Worker). Returns True if newly applied, False if already applied or
    vLLM is not installed.
    """
    global _APPLIED
    if _APPLIED:
        return False

    arg_utils_mod = _import_optional("vllm.engine.arg_utils")
    if arg_utils_mod is None:
        logger.debug("[xmonitor.vllm] vLLM not installed in this process.")
        return False

    # 1. CLI flags & env propagation
    _patch_engine_args(arg_utils_mod)

    # 2. Worker GPUModelRunner (load_model + execute_model + sample_tokens) & Worker RPCs
    gmr_mod = _import_optional("vllm.v1.worker.gpu_model_runner")
    if gmr_mod is not None:
        _patch_gpu_model_runner(gmr_mod)
    worker_mod = _import_optional("vllm.v1.worker.gpu_worker")
    if worker_mod is not None:
        _patch_gpu_worker_rpc(worker_mod)

    # 3. EngineCore & Scheduler (update_from_output, finish_requests, abort_requests, reset_prefix_cache)
    sched_mod = _import_optional("vllm.v1.core.sched.scheduler")
    core_mod = _import_optional("vllm.v1.engine.core")
    _patch_scheduler_and_core(sched_mod, core_mod)

    # 4. OpenAI Chat & Completion serving + protocol (modern vLLM 0.14–0.22+ AND legacy layout fallback)
    chat_mod = _import_optional("vllm.entrypoints.openai.chat_completion.serving") or _import_optional(
        "vllm.entrypoints.openai.serving_chat"
    )
    chat_proto = _import_optional("vllm.entrypoints.openai.chat_completion.protocol") or _import_optional(
        "vllm.entrypoints.openai.protocol"
    )
    _patch_openai_chat(chat_mod, chat_proto)

    comp_mod = _import_optional("vllm.entrypoints.openai.completion.serving") or _import_optional(
        "vllm.entrypoints.openai.serving_completion"
    )
    comp_proto = _import_optional("vllm.entrypoints.openai.completion.protocol") or chat_proto
    _patch_openai_completion(comp_mod, comp_proto)

    models_mod = _import_optional("vllm.entrypoints.openai.models.serving") or _import_optional(
        "vllm.entrypoints.openai.serving_models"
    )
    models_proto = _import_optional("vllm.entrypoints.openai.models.protocol") or chat_proto
    _patch_openai_models(models_mod, models_proto)

    _APPLIED = True
    logger.info("[xmonitor.vllm] Applied zero-edit in-memory vLLM V1 plugin cleanly.")
    return True
