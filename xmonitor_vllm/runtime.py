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
import inspect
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

from xmonitor.monitor import describe_monitor, extract_steering_vectors, load_monitor
from xmonitor.streaming_bank import MultiProbeBank, convert_legacy_checkpoint_to_bank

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
            if not hasattr(torch.ops, "xmonitor") or not hasattr(torch.ops.xmonitor, "vllm_steer_layer"):
                @torch.library.custom_op("xmonitor::vllm_steer_layer", mutates_args=())
                def _vllm_steer_layer(src: torch.Tensor, steer_buf: torch.Tensor) -> torch.Tensor:
                    n = src.shape[0]
                    cap = steer_buf.shape[0]
                    if n <= 0 or cap <= 0:
                        return src
                    if n <= cap:
                        delta = steer_buf[:n].to(dtype=src.dtype) if steer_buf.dtype != src.dtype else steer_buf[:n]
                        return src + delta
                    out = src.clone()
                    delta = steer_buf[:cap].to(dtype=src.dtype) if steer_buf.dtype != src.dtype else steer_buf[:cap]
                    out[:cap] = out[:cap] + delta
                    return out

                @_vllm_steer_layer.register_fake
                def _vllm_steer_layer_fake(src: torch.Tensor, steer_buf: torch.Tensor) -> torch.Tensor:
                    return torch.empty_like(src)
        _CAPTURE_OP_REGISTERED = True
    except Exception as exc:
        logger.warning("[xmonitor.vllm] Could not register torch.library.custom_op (%s); using direct copy fallback.", exc)
        _CAPTURE_OP_REGISTERED = True


def _apply_steer_to_tensor(h: torch.Tensor, steer_buf: torch.Tensor) -> torch.Tensor:
    """Add static per-token steering deltas `[max_N, d]` onto `[N, d]` or `[B, T, d]` tensor (CUDA-graph safe)."""
    orig_shape = h.shape
    h_2d = h.reshape(-1, orig_shape[-1]) if h.ndim == 3 else h
    if hasattr(torch.ops, "xmonitor") and hasattr(torch.ops.xmonitor, "vllm_steer_layer"):
        out_2d = torch.ops.xmonitor.vllm_steer_layer(h_2d, steer_buf)
    else:
        n = int(h_2d.shape[0])
        cap = int(steer_buf.shape[0])
        k = min(n, cap)
        if k <= 0:
            out_2d = h_2d
        elif n <= cap:
            delta = steer_buf[:n].to(dtype=h_2d.dtype) if steer_buf.dtype != h_2d.dtype else steer_buf[:n]
            out_2d = h_2d + delta
        else:
            out_2d = h_2d.clone()
            delta = steer_buf[:cap].to(dtype=h_2d.dtype) if steer_buf.dtype != h_2d.dtype else steer_buf[:cap]
            out_2d[:cap] = out_2d[:cap] + delta
    return out_2d.reshape(orig_shape) if h.ndim == 3 else out_2d


def _apply_steer_to_layer_output(output: Any, steer_buf: torch.Tensor) -> Any:
    """Apply static steering buffer to the residual stream returned by a vLLM decoder layer."""
    if isinstance(output, tuple):
        if len(output) >= 1 and isinstance(output[0], torch.Tensor):
            return (_apply_steer_to_tensor(output[0], steer_buf), *output[1:])
        return output
    if isinstance(output, torch.Tensor):
        return _apply_steer_to_tensor(output, steer_buf)
    return output


@torch.inference_mode()
def _compute_batch_logit_feats(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """Compute `[B, 4]` decode-time logit uncertainty stats `[tok_logprob, entropy, top1-top2 margin, tok_prob]` on GPU."""
    x = logits.float()
    if x.ndim == 1:
        x = x.unsqueeze(0)
    v = int(x.shape[-1])
    lse = torch.logsumexp(x, dim=-1, keepdim=True)
    log_probs = x - lse
    probs = torch.exp(log_probs)
    idx = token_ids.to(device=x.device, dtype=torch.long).reshape(-1)
    if idx.shape[0] > x.shape[0]:
        idx = idx[: x.shape[0]]
    elif idx.shape[0] < x.shape[0]:
        x = x[: idx.shape[0]]
        log_probs = log_probs[: idx.shape[0]]
        probs = probs[: idx.shape[0]]
    idx = idx.clamp(0, max(0, v - 1))
    tok_lp = log_probs.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    tok_p = torch.exp(tok_lp.clamp(min=-40.0))
    ent = (-(probs * log_probs.clamp(min=-100.0)).sum(dim=-1)).clamp(min=0.0)
    if v >= 2:
        top2 = torch.topk(x, k=2, dim=-1).values
        margin = (top2[:, 0] - top2[:, 1]).abs()
    else:
        margin = torch.zeros_like(tok_lp)
    return torch.stack((tok_lp, ent, margin, tok_p), dim=-1)


def _monitor_accepts_logit_feats(mon: Any) -> bool:
    """Detect whether a monitor (or any child of a CompositeMonitor) consumes decode-time `logit_feats`."""
    if mon is None:
        return False
    child_flags = getattr(mon, "_child_accepts_logits", None)
    if isinstance(child_flags, (list, tuple)):
        return any(bool(x) for x in child_flags)
    if getattr(mon, "accepts_logit_feats", False):
        return True
    fn = getattr(mon, "on_decode_step", None)
    if callable(fn):
        try:
            sig = inspect.signature(fn)
            return "logit_feats" in sig.parameters
        except Exception:
            return False
    return False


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
            if getattr(multi_probe_bank, "d_model", None):
                inferred_d = int(multi_probe_bank.d_model)
            elif getattr(multi_probe_bank, "linear_bank", None) is not None:
                inferred_d = int(multi_probe_bank.linear_bank.d_model)
            elif getattr(multi_probe_bank, "anchor_bank", None) is not None:
                inferred_d = int(multi_probe_bank.anchor_bank.d_model)
            elif getattr(multi_probe_bank, "attn_probes", None):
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

        # Steering vectors extracted from loaded monitors (converted once to GPU capture_dtype)
        raw_steer_bank = extract_steering_vectors(self.multi_probe_bank) if self.multi_probe_bank is not None else {}
        self._steering_bank_gpu: dict[str, dict[int, torch.Tensor]] = {}
        steered_layer_set: set[int] = set()
        for mname, per_l in raw_steer_bank.items():
            gpu_per_l: dict[int, torch.Tensor] = {}
            for l_id, vec_np in per_l.items():
                li = int(l_id)
                if 0 <= li < n_total_layers and vec_np.shape == (self.d_model,):
                    gpu_per_l[li] = torch.as_tensor(vec_np, dtype=self.capture_dtype, device=self.device).contiguous()
                    steered_layer_set.add(li)
            if gpu_per_l:
                self._steering_bank_gpu[mname] = gpu_per_l
        self.steered_layers: list[int] = sorted(steered_layer_set)
        self._steer_bufs: dict[int, torch.Tensor] = {
            li: torch.zeros(
                (self.max_num_batched_tokens, self.d_model),
                dtype=self.capture_dtype,
                device=self.device,
            )
            for li in self.steered_layers
        }
        self._last_step_steered: bool = False
        self._last_steered_n: int = 0
        self._steer_combo_cache: dict[tuple[tuple[str, float], ...], dict[int, torch.Tensor]] = {}

        # Decode-time logit uncertainty feature support (only computed if a loaded monitor consumes it!)
        self.needs_logit_feats: bool = _monitor_accepts_logit_feats(self.multi_probe_bank)
        self._pending_logit_feats: dict[str, torch.Tensor] = {}
        self._disabled_reqs: set[str] = set()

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
            f"logit_feats={self.needs_logit_feats} "
            f"steerable={sorted(self._steering_bank_gpu.keys())} "
            f"stream_interval={self.stream_interval}"
        )
        logger.info(msg)
        print(msg, flush=True)

    @property
    def has_steering_vectors(self) -> bool:
        return bool(self._steering_bank_gpu)

    def describe_monitors(self) -> dict[str, Any]:
        """Return JSON-serializable model-scoped monitor & steering metadata for `GET /v1/models`."""
        desc = describe_monitor(self.multi_probe_bank, tapped_layers=self.tapped_layers)
        desc["steerable_monitors"] = sorted(self._steering_bank_gpu.keys())
        return desc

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
            multi_bank, ckpt_layers, method_name = load_monitor(
                cfg.checkpoint,
                device=device,
                method=method_name,
                abort_probe=cfg.abort_probe,
            )
            if tapped_layers is None:
                tapped_layers = ckpt_layers
            elif ckpt_layers and tapped_layers != ckpt_layers:
                logger.warning(
                    "[xmonitor.vllm] --xmonitor-layers=%s overrides monitor tapped_layers=%s; using monitor layers %s for weight alignment.",
                    tapped_layers,
                    ckpt_layers,
                    ckpt_layers,
                )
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
        """Wrap ONLY tapped/steered decoder layers' `.forward` via CUDA-graph-safe custom ops."""
        tap_idx_by_layer = {layer_idx: pos for pos, layer_idx in enumerate(self.tapped_layers)}
        all_wrapped_layers = sorted(set(self.tapped_layers) | set(self.steered_layers))
        for layer_idx in all_wrapped_layers:
            layer = self.layers[layer_idx]
            orig_fwd = layer.forward
            self._orig_layer_forwards[layer_idx] = orig_fwd
            dst_buf = self._capture_bufs[tap_idx_by_layer[layer_idx]] if layer_idx in tap_idx_by_layer else None
            steer_buf = self._steer_bufs.get(layer_idx)

            def _make_wrapped(fn, cap_buf, s_buf):
                def _wrapped_forward(*args, **kwargs):
                    out = fn(*args, **kwargs)
                    if s_buf is not None:
                        out = _apply_steer_to_layer_output(out, s_buf)
                    if cap_buf is not None:
                        h_post = _extract_post_layer_hidden(out)
                        if h_post is not None:
                            _capture_into_static_buf(h_post, cap_buf)
                    return out

                return _wrapped_forward

            layer.forward = _make_wrapped(orig_fwd, dst_buf, steer_buf)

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
        """Grow static capture & steering buffers if a batch exceeds initial capacity."""
        if needed_tokens <= self.max_num_batched_tokens:
            return
        new_cap = max(needed_tokens, self.max_num_batched_tokens * 2)
        for i in range(len(self._capture_bufs)):
            self._capture_bufs[i] = torch.zeros(
                (new_cap, self.d_model),
                dtype=self.capture_dtype,
                device=self.device,
            )
        for li in list(self._steer_bufs.keys()):
            self._steer_bufs[li] = torch.zeros(
                (new_cap, self.d_model),
                dtype=self.capture_dtype,
                device=self.device,
            )
        self._last_step_steered = False
        self._last_steered_n = 0
        self.max_num_batched_tokens = new_cap
        # Re-bind wrappers to the resized buffers
        for layer_idx, orig_fwd in list(self._orig_layer_forwards.items()):
            self.layers[layer_idx].forward = orig_fwd
        self._orig_layer_forwards.clear()
        self._install_layer_wrappers()

    def _resolve_steer_combo(self, steer_spec: dict[str, float]) -> dict[int, torch.Tensor]:
        """Compose (and cache) GPU BF16 per-layer steering delta vectors for one `x_steer` dict."""
        key = tuple(sorted((str(k), round(float(v), 6)) for k, v in steer_spec.items() if abs(float(v)) > 1e-8))
        if not key:
            return {}
        cached = self._steer_combo_cache.get(key)
        if cached is not None:
            return cached
        per_layer_f32: dict[int, torch.Tensor] = {}
        for mname, alpha in key:
            per_l = self._steering_bank_gpu.get(mname)
            if not per_l:
                continue
            for li, vec in per_l.items():
                scaled = vec.float() * float(alpha)
                if li in per_layer_f32:
                    per_layer_f32[li] = per_layer_f32[li] + scaled
                else:
                    per_layer_f32[li] = scaled
        out = {li: v.to(dtype=self.capture_dtype).contiguous() for li, v in per_layer_f32.items()}
        if len(self._steer_combo_cache) >= 64:
            self._steer_combo_cache.clear()
        self._steer_combo_cache[key] = out
        return out

    @torch.inference_mode()
    def prepare_step_steering(
        self,
        *,
        req_ids: Sequence[str],
        num_scheduled_tokens: Sequence[int],
        steer_specs_by_req: dict[str, dict[str, float] | None],
    ) -> None:
        """Populate static per-layer steering buffers BEFORE `_model_forward()` (zero-cost when idle)."""
        if not self._steer_bufs:
            return
        active_slices: list[tuple[int, int, dict[int, torch.Tensor]]] = []
        offset = 0
        for rid, raw_k in zip(req_ids, num_scheduled_tokens):
            k = int(raw_k)
            if k <= 0:
                continue
            spec = steer_specs_by_req.get(rid)
            if spec:
                deltas = self._resolve_steer_combo(spec)
                if deltas:
                    active_slices.append((offset, offset + k, deltas))
            offset += k

        if not active_slices:
            if self._last_step_steered:
                clear_n = min(self._last_steered_n, self.max_num_batched_tokens)
                if clear_n > 0:
                    for buf in self._steer_bufs.values():
                        buf[:clear_n].zero_()
                self._last_step_steered = False
                self._last_steered_n = 0
            return

        total_tokens = offset
        if total_tokens > self.max_num_batched_tokens:
            self._ensure_capture_capacity(total_tokens)
        clear_n = min(max(total_tokens, self._last_steered_n), self.max_num_batched_tokens)
        for buf in self._steer_bufs.values():
            buf[:clear_n].zero_()
        for start, end, deltas in active_slices:
            end_c = min(end, self.max_num_batched_tokens)
            if end_c <= start:
                continue
            k = end_c - start
            for li, vec in deltas.items():
                buf = self._steer_bufs.get(li)
                if buf is not None:
                    buf[start:end_c].copy_(vec.unsqueeze(0).expand(k, -1))
        self._last_step_steered = True
        self._last_steered_n = min(total_tokens, self.max_num_batched_tokens)

    @torch.inference_mode()
    def record_sampled_logit_feats(
        self,
        req_ids: Sequence[str],
        logits: torch.Tensor | None,
        sampled_token_ids: Any,
    ) -> None:
        """Compute & stash `[4]` GPU logit stats per active request right after `sample_tokens()`."""
        if not self.needs_logit_feats or logits is None or sampled_token_ids is None or not req_ids:
            return
        if len(self._disabled_reqs) >= len(req_ids) and all(rid in self._disabled_reqs for rid in req_ids):
            return
        if isinstance(sampled_token_ids, torch.Tensor):
            tok_t = sampled_token_ids[:, 0] if sampled_token_ids.ndim >= 2 else sampled_token_ids
        elif isinstance(sampled_token_ids, (list, tuple)):
            if not sampled_token_ids:
                return
            first_ids = [
                int(row[0]) if isinstance(row, (list, tuple)) and row else (int(row) if isinstance(row, int) else 0)
                for row in sampled_token_ids
            ]
            tok_t = torch.tensor(first_ids, dtype=torch.long, device=logits.device)
        else:
            return
        n = min(len(req_ids), int(logits.shape[0]), int(tok_t.shape[0]))
        if n <= 0:
            return
        lf = _compute_batch_logit_feats(logits[:n], tok_t[:n])  # [n, 4] float32 on GPU (zero CPU sync!)
        for i in range(n):
            rid = req_ids[i]
            if rid not in self._disabled_reqs:
                self._pending_logit_feats[rid] = lf[i]

    def release_request(self, req_id: str) -> None:
        """Immediately release all per-request probe state (on finish or abort)."""
        sid = self._req_to_slot.pop(req_id, None)
        self._req_prompt_ids.pop(req_id, None)
        self._req_last_stream_emit.pop(req_id, None)
        self._req_cudagraph_captured.pop(req_id, None)
        self._pending_logit_feats.pop(req_id, None)
        self._disabled_reqs.discard(req_id)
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
        disabled_req_ids: set[str] | None = None,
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

        if disabled_req_ids:
            self._disabled_reqs.update(disabled_req_ids)
        # Fast zero-work bypass when every request in the step has `x_monitor: false`
        if self._disabled_reqs and all(rid in self._disabled_reqs for rid in req_ids):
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
        fast_decode_rids: list[str] = []
        fast_decode_indices: list[int] = []
        multi_decode_ops: list[tuple[int, str, torch.Tensor]] = []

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
            if rid in self._disabled_reqs:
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
                        fast_decode_rids.append(rid)
                        fast_decode_indices.append(offset + p_k)
                    else:
                        multi_decode_ops.append((slot_id, rid, d_slice))
                    self._raw_decode_counts[rid] = self._raw_decode_counts.get(rid, 0) + d_k
            else:
                if actual_k == 1:
                    fast_decode_slots.append(slot_id)
                    fast_decode_rids.append(rid)
                    fast_decode_indices.append(offset)
                else:
                    multi_decode_ops.append((slot_id, rid, stacked[offset:end]))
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

        # 3. Route all 1-token decode requests in ONE fused GPU GEMM (with aligned GPU logit_feats!)
        if fast_decode_slots:
            if len(fast_decode_indices) == total_tokens and fast_decode_indices[0] == 0 and fast_decode_indices[-1] == total_tokens - 1:
                d_stacked = stacked
            else:
                idx_t = torch.tensor(fast_decode_indices, dtype=torch.long, device=stacked.device)
                d_stacked = stacked.index_select(0, idx_t)
            if self.needs_logit_feats:
                lfs = [self._pending_logit_feats.pop(rid, None) for rid in fast_decode_rids]
                if any(x is not None for x in lfs):
                    zero4 = torch.zeros(4, dtype=torch.float32, device=d_stacked.device)
                    d_lf = torch.stack([x if x is not None else zero4 for x in lfs], dim=0)
                    self.multi_probe_bank.on_decode_step(fast_decode_slots, d_stacked, logit_feats=d_lf)
                else:
                    self.multi_probe_bank.on_decode_step(fast_decode_slots, d_stacked)
            else:
                self.multi_probe_bank.on_decode_step(fast_decode_slots, d_stacked)

        # 4. Route any multi-token decode slices (e.g. speculative decode or mixed boundary)
        for sid, rid, d_slice in multi_decode_ops:
            lf_first = self._pending_logit_feats.pop(rid, None) if self.needs_logit_feats else None
            for t in range(int(d_slice.shape[0])):
                if self.needs_logit_feats and t == 0 and lf_first is not None:
                    self.multi_probe_bank.on_decode_step([sid], d_slice[t : t + 1], logit_feats=lf_first.unsqueeze(0))
                else:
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
        self._pending_logit_feats.pop(req_id, None)
        self._disabled_reqs.discard(req_id)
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


# Backward-compatible alias (shared implementation now lives in `xmonitor.serving.streaming_bank`)
_convert_legacy_checkpoint_to_bank = convert_legacy_checkpoint_to_bank
