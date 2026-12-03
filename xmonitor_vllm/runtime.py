"""Production vLLM V1 ModelRunner Runtime for Read-Only `x_monitor` Telemetry.

Provides full feature, numerical, CUDA-graph, and prefix-cache parity with
`SGLangXMonitorRuntime`:
  - Rank 0 only, post-layer residual stream (`hidden_states + residual`) on any
    vLLM decoder model (`Qwen3_5`, `Qwen3`, `Qwen2`, `Llama`, `Gemma`, `Mistral`, etc.).
  - 100% `torch.compile` + Piecewise/Full CUDA Graph compatible via a static
    pre-allocated GPU capture buffer mutated inside `torch.ops.xmonitor.vllm_capture_layer`
    (zero Dynamo graph breaks, zero DCE elimination, zero extra CPU syncs during decode).
  - Unified mixed-batch routing (prefill + chunked prefill + Automatic Prefix Caching +
    pure decode + speculative decode tokens in the same vLLM V1 step).
  - Exact Automatic Prefix Caching (APC) invariance via `MultiProbeBank`'s two-tier CPU
    float32 LRU prefix-anchor & prompt-state cache, flushed cleanly on `reset_prefix_cache()`.
  - Loads any `xmonitor_v2_multi_probe_bank` `.pt` pack trained by `xmonitor_train`,
    plus v0.1 DoM/linear checkpoints or raw telemetry mode.
  - Emits the exact same `x_monitor` JSON payload schema (both mid-generation
    `stream_update` and `final`) as SGLang so `guard_proxy`, OpenCode, and Pi work unchanged.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from .streaming_bank import MultiProbeBank

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Process-local active runtime registry (enables zero-IPC access in UniProcExecutor
# and clean lookup from Scheduler / EngineCore hooks in TP=1 single-process mode).
# ---------------------------------------------------------------------------
_ACTIVE_RUNTIME_LOCK = threading.Lock()
_ACTIVE_VLLM_RUNTIME: "VLLMXMonitorRuntime | None" = None


def set_active_vllm_runtime(rt: "VLLMXMonitorRuntime | None") -> None:
    global _ACTIVE_VLLM_RUNTIME
    with _ACTIVE_RUNTIME_LOCK:
        _ACTIVE_VLLM_RUNTIME = rt


def get_active_vllm_runtime() -> "VLLMXMonitorRuntime | None":
    with _ACTIVE_RUNTIME_LOCK:
        return _ACTIVE_VLLM_RUNTIME


# ---------------------------------------------------------------------------
# CUDA-Graph & torch.compile-safe custom op for copying tapped layer activations
# into pre-allocated static GPU buffers.
#
# Marking `mutates_args=("dst",)` guarantees PyTorch Dynamo / AOTAutograd /
# Inductor NEVER dead-code-eliminate the copy and replay it verbatim inside
# both Piecewise and Full CUDA Graphs.
# ---------------------------------------------------------------------------
_CAPTURE_OP_REGISTERED = False


def _ensure_capture_custom_op() -> None:
    global _CAPTURE_OP_REGISTERED
    if _CAPTURE_OP_REGISTERED:
        return
    try:
        if hasattr(torch.library, "custom_op"):
            if not hasattr(torch.ops, "xmonitor") or not hasattr(torch.ops.xmonitor, "vllm_capture_layer"):
                @torch.library.custom_op("xmonitor::vllm_capture_layer", mutates_args=("dst",))
                def _vllm_capture_layer(src: torch.Tensor, dst: torch.Tensor) -> None:
                    n = src.shape[0]
                    cap = dst.shape[0]
                    if n <= 0 or cap <= 0:
                        return
                    k = n if n <= cap else cap
                    if src.dtype != dst.dtype:
                        dst[:k].copy_(src[:k].to(dtype=dst.dtype))
                    else:
                        dst[:k].copy_(src[:k])

                @_vllm_capture_layer.register_fake
                def _vllm_capture_layer_fake(src: torch.Tensor, dst: torch.Tensor) -> None:
                    return None
        _CAPTURE_OP_REGISTERED = True
    except Exception as exc:
        logger.warning("[xmonitor.vllm] Could not register torch.library.custom_op (%s); using direct copy fallback.", exc)
        _CAPTURE_OP_REGISTERED = True


def _capture_into_static_buf(h_post: torch.Tensor, dst: torch.Tensor) -> None:
    """Write [N, d] post-layer hidden state into static buffer `dst` [max_N, d]."""
    if h_post.ndim == 3:
        h_2d = h_post.reshape(-1, h_post.shape[-1])
    else:
        h_2d = h_post
    if hasattr(torch.ops, "xmonitor") and hasattr(torch.ops.xmonitor, "vllm_capture_layer"):
        torch.ops.xmonitor.vllm_capture_layer(h_2d, dst)
    else:
        n = min(int(h_2d.shape[0]), int(dst.shape[0]))
        if n > 0:
            dst[:n].copy_(h_2d[:n].to(dtype=dst.dtype))


def _discover_vllm_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the transformer decoder layers ModuleList on any vLLM model."""
    candidates = [
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
        ("layers",),
    ]
    for path in candidates:
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list)) and len(cur) > 0:
            return cur
    raise RuntimeError(f"Could not locate decoder layers ModuleList on vLLM model {type(model).__name__}")


def _extract_post_layer_hidden(output: Any) -> torch.Tensor | None:
    """Reconstruct post-layer residual stream `hidden_states + residual` from vLLM decoder layer output."""
    if isinstance(output, tuple):
        if len(output) >= 2 and isinstance(output[0], torch.Tensor) and isinstance(output[1], torch.Tensor):
            return output[0] + output[1]
        if len(output) >= 1 and isinstance(output[0], torch.Tensor):
            return output[0]
        return None
    if isinstance(output, torch.Tensor):
        return output
    return None


@dataclass
class XMonitorVLLMConfig:
    """Engine-agnostic configuration parsed from CLI flags or XMONITOR_* env vars."""

    enabled: bool = False
    checkpoint: str | None = None
    method: str = "auto"
    layers: str | None = None
    stream_interval: int = 0
    abort_probe: str | None = None

    @classmethod
    def from_env(cls) -> "XMonitorVLLMConfig":
        raw_en = os.environ.get("XMONITOR_ENABLE", "").strip().lower()
        ckpt = os.environ.get("XMONITOR_CHECKPOINT") or None
        enabled = raw_en in ("1", "true", "yes", "on") or bool(ckpt and raw_en != "0")
        return cls(
            enabled=enabled,
            checkpoint=ckpt,
            method=os.environ.get("XMONITOR_METHOD", "auto") or "auto",
            layers=os.environ.get("XMONITOR_LAYERS") or None,
            stream_interval=int(os.environ.get("XMONITOR_STREAM_INTERVAL", "0") or 0),
            abort_probe=os.environ.get("XMONITOR_ABORT_PROBE") or None,
        )

    def to_env_dict(self) -> dict[str, str]:
        out: dict[str, str] = {
            "XMONITOR_ENABLE": "1" if self.enabled else "0",
            "XMONITOR_METHOD": str(self.method or "auto"),
            "XMONITOR_STREAM_INTERVAL": str(int(self.stream_interval or 0)),
        }
        if self.checkpoint:
            out["XMONITOR_CHECKPOINT"] = str(self.checkpoint)
        if self.layers:
            out["XMONITOR_LAYERS"] = str(self.layers)
        if self.abort_probe:
            out["XMONITOR_ABORT_PROBE"] = str(self.abort_probe)
        return out


def compute_isolated_vllm_cache_root(cfg: XMonitorVLLMConfig, base_cache_root: str | None = None) -> str:
    """Return an isolated `VLLM_CACHE_ROOT` keyed by x_monitor layer config.

    Prevents vLLM's AOT `torch_compile_cache` from sharing compiled graphs between
    stock vLLM (without `xmonitor::vllm_capture_layer`) and `xmonitor-vllm` (with
    layer-capture ops baked into the compiled FX graph), while preserving warm AOT
    compile cache reuse across restarts of the same x_monitor configuration.
    """
    base = base_cache_root or os.environ.get("VLLM_CACHE_ROOT") or os.path.join(os.path.expanduser("~"), ".cache", "vllm")
    if "/xmonitor/xm_" in base.replace("\\", "/"):
        return base
    sig = f"layers={cfg.layers or 'auto'}|ckpt={cfg.checkpoint or 'none'}"
    tag = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:10]
    return os.path.join(base, "xmonitor", f"xm_{tag}")


class VLLMXMonitorRuntime:
    """In-worker vLLM V1 runtime managing static layer capture and MultiProbeBank scoring."""

    def __init__(
        self,
        model: nn.Module,
        tapped_layers: list[int],
        device: str | torch.device,
        *,
        multi_probe_bank: MultiProbeBank | None = None,
        max_num_batched_tokens: int = 8192,
        d_model: int | None = None,
        capture_dtype: torch.dtype | None = None,
        stream_interval: int = 0,
        method_name: str = "xmonitor_v2_multi_probe_bank",
        checkpoint_path: str | None = None,
    ) -> None:
        _ensure_capture_custom_op()
        self.model = model
        self.layers = _discover_vllm_layers(model)
        n_total_layers = len(self.layers)
        self.tapped_layers = sorted({int(i) for i in tapped_layers if 0 <= int(i) < n_total_layers})
        if not self.tapped_layers:
            raise ValueError(f"No valid tapped layers in {tapped_layers} for model with {n_total_layers} layers")

        self.device = torch.device(device)
        self.multi_probe_bank = multi_probe_bank
        self.stream_interval = max(0, int(stream_interval))
        self.method_name = method_name
        self.checkpoint_path = checkpoint_path

        # Infer d_model and model dtype cleanly
        inferred_d = d_model
        inferred_dtype = capture_dtype
        if inferred_d is None and multi_probe_bank is not None:
            if multi_probe_bank.linear_bank is not None:
                inferred_d = int(multi_probe_bank.linear_bank.d_model)
            elif multi_probe_bank.anchor_bank is not None:
                inferred_d = int(multi_probe_bank.anchor_bank.d_model)
            elif multi_probe_bank.attn_probes:
                first_mod = next(iter(multi_probe_bank.attn_probes.values()))[1]
                inferred_d = int(first_mod.in_dim) // max(1, len(self.tapped_layers))
        if inferred_d is None or inferred_dtype is None:
            for p in model.parameters():
                if inferred_dtype is None and p.is_floating_point():
                    inferred_dtype = p.dtype
                if inferred_d is None and p.ndim >= 2:
                    inferred_d = int(p.shape[-1])
                if inferred_d is not None and inferred_dtype is not None:
                    break
        self.d_model = int(inferred_d or 1)
        self.capture_dtype = inferred_dtype or torch.bfloat16
        self.max_num_batched_tokens = max(256, int(max_num_batched_tokens))

        # Static per-layer GPU capture buffers: [max_num_batched_tokens, d_model].
        # Kept as separate 2D tensors per tapped layer so each tapped layer's custom_op
        # mutates its own contiguous static buffer with fixed CUDA-graph addresses.
        self._capture_bufs: list[torch.Tensor] = [
            torch.zeros(
                (self.max_num_batched_tokens, self.d_model),
                dtype=self.capture_dtype,
                device=self.device,
            )
            for _ in self.tapped_layers
        ]

        # Track patched layer forwards for clean teardown in tests
        self._orig_layer_forwards: dict[int, Any] = {}
        self._install_layer_wrappers()

        # Monotonic slot allocation keyed by unique string `req_id` (zero slot-reuse races!)
        self._next_slot_id: int = 1
        self._req_to_slot: dict[str, int] = {}
        self._req_prompt_ids: dict[str, tuple[int, ...]] = {}
        self._req_last_stream_emit: dict[str, int] = {}
        self._req_cudagraph_captured: dict[str, bool] = {}
        # Fallback telemetry counters when running without a checkpoint (telemetry-only mode)
        self._raw_decode_counts: dict[str, int] = {}
        self._raw_prompt_counts: dict[str, int] = {}
        self._raw_last_norms: dict[str, list[float]] = {}

        msg = (
            f"[xmonitor.vllm] Initialized runtime: layers={self.tapped_layers} "
            f"d_model={self.d_model} max_tokens={self.max_num_batched_tokens} "
            f"dtype={self.capture_dtype} "
            f"probes={self.multi_probe_bank.total_probes if self.multi_probe_bank is not None else 0} "
            f"stream_interval={self.stream_interval}"
        )
        logger.info(msg)
        print(msg, flush=True)

    @classmethod
    def from_config(
        cls,
        model: nn.Module,
        cfg: XMonitorVLLMConfig,
        *,
        device: str | torch.device,
        max_num_batched_tokens: int = 8192,
        tp_rank: int = 0,
        d_model: int | None = None,
    ) -> "VLLMXMonitorRuntime | None":
        if not cfg.enabled:
            return None
        if int(tp_rank) != 0:
            logger.info("[xmonitor.vllm] Skipping x_monitor attachment on tp_rank=%d (rank 0 only).", tp_rank)
            return None

        multi_bank: MultiProbeBank | None = None
        tapped_layers: list[int] | None = None
        method_name = cfg.method or "auto"

        if cfg.layers:
            tapped_layers = [int(x.strip()) for x in str(cfg.layers).split(",") if x.strip()]

        if cfg.checkpoint:
            ckpt_p = Path(cfg.checkpoint)
            if not ckpt_p.exists():
                raise FileNotFoundError(f"[xmonitor.vllm] Checkpoint not found: {ckpt_p}")
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            fmt = ckpt.get("format") if isinstance(ckpt, dict) else None
            if fmt == "xmonitor_v2_multi_probe_bank":
                multi_bank = MultiProbeBank.from_checkpoint(
                    ckpt,
                    device=device,
                    abort_probe=cfg.abort_probe,
                )
                ckpt_layers = [int(x) for x in ckpt.get("tapped_layers", [])]
                if tapped_layers is None:
                    tapped_layers = ckpt_layers
                elif ckpt_layers and tapped_layers != ckpt_layers:
                    logger.warning(
                        "[xmonitor.vllm] --xmonitor-layers=%s overrides checkpoint tapped_layers=%s; using checkpoint layers %s for weight alignment.",
                        tapped_layers,
                        ckpt_layers,
                        ckpt_layers,
                    )
                    tapped_layers = ckpt_layers
                method_name = "xmonitor_v2_multi_probe_bank"
            else:
                # Legacy v0.1 single-probe checkpoint bridge -> wrap linear/DoM into a 1-probe MultiProbeBank
                multi_bank, ckpt_layers, method_name = _convert_legacy_checkpoint_to_bank(
                    ckpt, method=method_name, device=device, abort_probe=cfg.abort_probe
                )
                if tapped_layers is None:
                    tapped_layers = ckpt_layers

        if not tapped_layers:
            # Architecture-agnostic depth heuristic matching xmonitor_train (e.g. [15,31,39,47,63] on 64L)
            n_l = len(_discover_vllm_layers(model))
            fracs = (0.25, 0.50, 0.625, 0.75, 0.985)
            tapped_layers = sorted(
                {min(n_l - 1, max(0, int(round(f * n_l)) - 1)) if f < 0.98 else n_l - 1 for f in fracs}
            )

        rt = cls(
            model=model,
            tapped_layers=tapped_layers,
            device=device,
            multi_probe_bank=multi_bank,
            max_num_batched_tokens=max_num_batched_tokens,
            d_model=d_model,
            stream_interval=cfg.stream_interval,
            method_name=method_name,
            checkpoint_path=cfg.checkpoint,
        )
        set_active_vllm_runtime(rt)
        return rt

    def _install_layer_wrappers(self) -> None:
        """Wrap ONLY the tapped decoder layers' `.forward` so activations copy via custom_op."""
        for tap_pos, layer_idx in enumerate(self.tapped_layers):
            layer = self.layers[layer_idx]
            orig_fwd = layer.forward
            self._orig_layer_forwards[layer_idx] = orig_fwd
            buf = self._capture_bufs[tap_pos]

            def _make_wrapped(fn, dst_buf):
                def _wrapped_forward(*args, **kwargs):
                    out = fn(*args, **kwargs)
                    h_post = _extract_post_layer_hidden(out)
                    if h_post is not None:
                        _capture_into_static_buf(h_post, dst_buf)
                    return out

                return _wrapped_forward

            layer.forward = _make_wrapped(orig_fwd, buf)

    def uninstall(self) -> None:
        """Restore original decoder layer forwards (useful in tests)."""
        for layer_idx, orig_fwd in self._orig_layer_forwards.items():
            self.layers[layer_idx].forward = orig_fwd
        self._orig_layer_forwards.clear()
        if get_active_vllm_runtime() is self:
            set_active_vllm_runtime(None)

    def _get_or_alloc_slot(self, req_id: str) -> int:
        sid = self._req_to_slot.get(req_id)
        if sid is None:
            sid = self._next_slot_id
            self._next_slot_id += 1
            self._req_to_slot[req_id] = sid
        return sid

    def _ensure_capture_capacity(self, needed_tokens: int) -> None:
        """Grow static buffers if an unusually large eager prefill batch exceeds initial capacity."""
        if needed_tokens <= self.max_num_batched_tokens:
            return
        new_cap = max(needed_tokens, self.max_num_batched_tokens * 2)
        for i in range(len(self._capture_bufs)):
            self._capture_bufs[i] = torch.zeros(
                (new_cap, self.d_model),
                dtype=self.capture_dtype,
                device=self.device,
            )
        self.max_num_batched_tokens = new_cap
        # Re-bind wrappers to the resized buffers
        for layer_idx, orig_fwd in list(self._orig_layer_forwards.items()):
            self.layers[layer_idx].forward = orig_fwd
        self._orig_layer_forwards.clear()
        self._install_layer_wrappers()

    def release_request(self, req_id: str) -> None:
        """Immediately release all per-request probe state (on finish or abort)."""
        sid = self._req_to_slot.pop(req_id, None)
        self._req_prompt_ids.pop(req_id, None)
        self._req_last_stream_emit.pop(req_id, None)
        self._req_cudagraph_captured.pop(req_id, None)
        self._raw_decode_counts.pop(req_id, None)
        self._raw_prompt_counts.pop(req_id, None)
        self._raw_last_norms.pop(req_id, None)
        if sid is not None and self.multi_probe_bank is not None:
            self.multi_probe_bank.release_slot(sid)

    def on_reset_prefix_cache(self) -> None:
        """Flush prefix-anchor & prompt-state LRU caches when vLLM resets APC."""
        if self.multi_probe_bank is not None:
            self.multi_probe_bank.clear_prefix_caches()
        logger.info("[xmonitor.vllm] Cleared prefix-anchor and prompt-state caches after reset_prefix_cache().")

    @torch.inference_mode()
    def on_step_after_forward(
        self,
        *,
        req_ids: Sequence[str],
        num_scheduled_tokens_by_req: dict[str, int],
        num_prompt_tokens_by_idx: Sequence[int],
        num_computed_before_by_idx: Sequence[int],
        prompt_token_ids_by_req: dict[str, Sequence[int] | None] | None = None,
        finished_req_ids: Sequence[str] | set[str] | None = None,
        cudagraph_captured: bool = False,
    ) -> None:
        """Consume static captured hidden states `[total_unpadded, L, d]` after `_model_forward()`.

        Handles ALL vLLM V1 unified batch topologies in one pass:
          - Full prefill (`num_computed_before == 0, k == num_prompt`)
          - Chunked prefill (`num_computed_before < num_prompt`)
          - Automatic Prefix Caching (`num_computed_before > 0` on first step of request)
          - Pure decode (`num_computed_before >= num_prompt`, batched into ONE fused GEMM!)
          - Mixed prefill + decode requests in the same forward batch
          - Speculative decode (`k > 1` decode tokens)
        """
        # 1. Clean up any requests reported finished/aborted before this step
        if finished_req_ids:
            for fid in finished_req_ids:
                # Guard against rare abort+resubmit with same req_id in the same step
                if fid not in num_scheduled_tokens_by_req:
                    self.release_request(fid)

        n_reqs = len(req_ids)
        if n_reqs == 0:
            return

        total_tokens = sum(int(num_scheduled_tokens_by_req.get(rid, 0)) for rid in req_ids)
        if total_tokens <= 0:
            return
        if total_tokens > self.max_num_batched_tokens:
            logger.warning(
                "[xmonitor.vllm] Batch total_tokens=%d exceeded capture buffer %d; clamping.",
                total_tokens,
                self.max_num_batched_tokens,
            )
            total_tokens = self.max_num_batched_tokens

        # Stack `[total_tokens, L, d]` from the static per-layer capture buffers (on GPU, zero sync!)
        stacked = torch.stack([buf[:total_tokens] for buf in self._capture_bufs], dim=1)  # [T_unpadded, L, d]

        # Partition slices into prefill chunks vs fast batched 1-token decode vs multi-token decode
        prefill_slots: list[int] = []
        prefill_lens: list[int] = []
        prefill_prefix_lens: list[int] = []
        prefill_origin_ids: list[Sequence[int] | None] = []
        prefill_slices: list[torch.Tensor] = []

        fast_decode_slots: list[int] = []
        fast_decode_indices: list[int] = []
        multi_decode_ops: list[tuple[int, torch.Tensor]] = []

        offset = 0
        for idx in range(n_reqs):
            rid = req_ids[idx]
            k = int(num_scheduled_tokens_by_req.get(rid, 0))
            if k <= 0 or offset >= total_tokens:
                continue
            end = min(offset + k, total_tokens)
            actual_k = end - offset
            if actual_k <= 0:
                offset = end
                continue

            slot_id = self._get_or_alloc_slot(rid)
            if cudagraph_captured:
                self._req_cudagraph_captured[rid] = True

            # Cache full prompt token IDs once per request for APC prefix-anchor matching
            if rid not in self._req_prompt_ids and prompt_token_ids_by_req is not None:
                pids = prompt_token_ids_by_req.get(rid)
                if pids is not None and len(pids) > 0:
                    self._req_prompt_ids[rid] = tuple(int(x) for x in pids)

            num_prompt = int(num_prompt_tokens_by_idx[idx])
            num_comp_before = int(num_computed_before_by_idx[idx])

            if num_comp_before < num_prompt:
                p_k = min(actual_k, num_prompt - num_comp_before)
                d_k = actual_k - p_k
                if p_k > 0:
                    prefill_slots.append(slot_id)
                    prefill_lens.append(p_k)
                    prefill_prefix_lens.append(num_comp_before)
                    prefill_origin_ids.append(self._req_prompt_ids.get(rid))
                    prefill_slices.append(stacked[offset : offset + p_k])
                    self._raw_prompt_counts[rid] = max(self._raw_prompt_counts.get(rid, 0), num_comp_before + p_k)
                if d_k > 0:
                    d_slice = stacked[offset + p_k : end]
                    if d_k == 1:
                        fast_decode_slots.append(slot_id)
                        fast_decode_indices.append(offset + p_k)
                    else:
                        multi_decode_ops.append((slot_id, d_slice))
                    self._raw_decode_counts[rid] = self._raw_decode_counts.get(rid, 0) + d_k
            else:
                if actual_k == 1:
                    fast_decode_slots.append(slot_id)
                    fast_decode_indices.append(offset)
                else:
                    multi_decode_ops.append((slot_id, stacked[offset:end]))
                self._raw_decode_counts[rid] = self._raw_decode_counts.get(rid, 0) + actual_k

            if self.multi_probe_bank is None:
                # Telemetry-only fallback norm tracking
                last_h = stacked[end - 1].float()
                self._raw_last_norms[rid] = [round(float(x), 4) for x in last_h.norm(dim=-1).tolist()]

            offset = end

        if self.multi_probe_bank is None:
            return

        # 2. Route prefill chunks (with APC prefix_lens + origin_input_ids for exact cache invariance!)
        if prefill_slots:
            p_stacked = prefill_slices[0] if len(prefill_slices) == 1 else torch.cat(prefill_slices, dim=0)
            self.multi_probe_bank.on_prefill_step(
                prefill_slots,
                prefill_lens,
                p_stacked,
                prefix_lens=prefill_prefix_lens,
                origin_input_ids_list=prefill_origin_ids,
            )

        # 3. Route all 1-token decode requests in ONE fused GPU GEMM!
        if fast_decode_slots:
            if len(fast_decode_indices) == total_tokens and fast_decode_indices[0] == 0 and fast_decode_indices[-1] == total_tokens - 1:
                d_stacked = stacked
            else:
                idx_t = torch.tensor(fast_decode_indices, dtype=torch.long, device=stacked.device)
                d_stacked = stacked.index_select(0, idx_t)
            self.multi_probe_bank.on_decode_step(fast_decode_slots, d_stacked)

        # 4. Route any multi-token decode slices (e.g. speculative decode or mixed boundary)
        for sid, d_slice in multi_decode_ops:
            for t in range(int(d_slice.shape[0])):
                self.multi_probe_bank.on_decode_step([sid], d_slice[t : t + 1])

    def should_emit_stream_update(self, req_id: str) -> bool:
        """Return True when active `req_id` has hit the next `stream_interval` decode boundary."""
        if self.stream_interval <= 0:
            return False
        sid = self._req_to_slot.get(req_id)
        if sid is None:
            return False
        if self.multi_probe_bank is not None:
            d_cnt = self.multi_probe_bank.decode_count(sid)
        else:
            d_cnt = self._raw_decode_counts.get(req_id, 0)
        if d_cnt <= 0 or (d_cnt % self.stream_interval) != 0:
            return False
        if self._req_last_stream_emit.get(req_id, 0) >= d_cnt:
            return False
        self._req_last_stream_emit[req_id] = d_cnt
        return True

    def snapshot_request(self, req_id: str) -> dict[str, Any] | None:
        """Non-destructive mid-generation `stream_update` snapshot matching SGLang's exact schema."""
        sid = self._req_to_slot.get(req_id)
        if sid is None:
            return None
        cg = bool(self._req_cudagraph_captured.get(req_id, False))
        if self.multi_probe_bank is not None:
            return self.multi_probe_bank.build_payload(
                slot_id=sid,
                session_id=req_id,
                event_type="stream_update",
                release=False,
                cuda_graph_captured=cg,
            )
        return self._build_telemetry_only_payload(req_id, event_type="stream_update", cuda_graph_captured=cg)

    def finalize_request(self, req_id: str) -> dict[str, Any] | None:
        """Read final `x_monitor` payload and release all per-request state cleanly."""
        sid = self._req_to_slot.pop(req_id, None)
        self._req_prompt_ids.pop(req_id, None)
        self._req_last_stream_emit.pop(req_id, None)
        cg = bool(self._req_cudagraph_captured.pop(req_id, False))
        if sid is None:
            return None
        if self.multi_probe_bank is not None:
            return self.multi_probe_bank.build_payload(
                slot_id=sid,
                session_id=req_id,
                event_type="final",
                release=True,
                cuda_graph_captured=cg,
            )
        payload = self._build_telemetry_only_payload(req_id, event_type="final", cuda_graph_captured=cg)
        self._raw_decode_counts.pop(req_id, None)
        self._raw_prompt_counts.pop(req_id, None)
        self._raw_last_norms.pop(req_id, None)
        return payload

    def _build_telemetry_only_payload(
        self, req_id: str, *, event_type: str, cuda_graph_captured: bool
    ) -> dict[str, Any]:
        d_toks = self._raw_decode_counts.get(req_id, 0)
        p_toks = self._raw_prompt_counts.get(req_id, 0)
        return {
            "session_id": str(req_id),
            "event_type": event_type,
            "status": "telemetry_only",
            "token_index": d_toks,
            "risk_prob": None,
            "enacted_prob": None,
            "alerts": [],
            "warnings": [],
            "abort_triggered": False,
            "probes": {},
            "capture_stats": {
                "n_probes": 0,
                "tapped_layers": self.tapped_layers,
                "prompt_tokens": p_toks,
                "decode_tokens": d_toks,
                "cuda_graph_captured": cuda_graph_captured,
                "layer_norms": self._raw_last_norms.get(req_id, []),
                "engine": "vllm",
            },
        }


def _convert_legacy_checkpoint_to_bank(
    ckpt: dict[str, Any],
    *,
    method: str,
    device: str | torch.device,
    abort_probe: str | None = None,
) -> tuple[MultiProbeBank, list[int], str]:
    """Bridge legacy v0.1 DoM / linear checkpoints into `MultiProbeBank` so vLLM serves them seamlessly."""
    from .streaming_bank import FusedLinearProbeBank, ProbeSpec

    # Support either direct `{tapped_layers, weight, bias}` or bundled `{methods: {name: ...}}`
    entry = ckpt
    chosen = method
    if isinstance(ckpt.get("methods"), dict):
        methods = ckpt["methods"]
        if method == "auto" or method not in methods:
            chosen = next(iter(methods.keys()))
        entry = methods[chosen]

    layers = [int(x) for x in (entry.get("tapped_layers") or ckpt.get("tapped_layers") or [])]
    w_raw = entry.get("weights") if entry.get("weights") is not None else entry.get("w")
    if w_raw is None:
        raise ValueError(
            f"[xmonitor.vllm] Checkpoint format not recognized as xmonitor_v2_multi_probe_bank "
            f"and no linear/DoM weights found under method={chosen!r}."
        )
    w = torch.as_tensor(w_raw, dtype=torch.float32)
    if w.ndim == 2:
        w = w.unsqueeze(-1)  # [L, d, 1]
    elif w.ndim == 1:
        w = w.view(max(1, len(layers)), -1, 1)
    b = torch.as_tensor([float(entry.get("bias", 0.0))], dtype=torch.float32)
    spec = ProbeSpec(
        name=str(chosen if chosen != "auto" else "legacy_probe"),
        category="misalignment",
        kind="dom",
        pooling=str(entry.get("pooling", "mean")),
        platt_a=float(entry.get("platt_a", 1.0)),
        platt_b=float(entry.get("platt_b", 0.0)),
        tau_warn=float(entry.get("tau_warn", 0.30)),
        tau_alert=float(entry.get("tau_alert", 0.50)),
    )
    lin_bank = FusedLinearProbeBank([spec], w, b, device=device)
    bank = MultiProbeBank(
        tapped_layers=layers,
        linear_bank=lin_bank,
        abort_probe=abort_probe,
        device=device,
    )
    return bank, layers, spec.name
