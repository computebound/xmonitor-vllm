"""Unit tests for decode-time logit_feats, live CUDA-graph-safe x_steer, and x_monitor:false bypass in xmonitor-vllm."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from xmonitor.monitor import CompositeMonitor, StreamingMonitor
from xmonitor_train.architectures import ElenxFusionMonitor
from xmonitor_vllm.runtime import (
    VLLMXMonitorRuntime,
    _compute_batch_logit_feats,
)


class _ToyLayer(nn.Module):
    def __init__(self, d: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.w.weight.copy_(torch.randn(d, d, generator=g) * 0.1)

    def forward(self, hidden_states: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is None:
            residual = hidden_states
            delta = self.w(hidden_states)
        else:
            x = hidden_states + residual
            residual = x
            delta = self.w(x)
        return delta, residual


class _ToyModel(nn.Module):
    def __init__(self, n_layers: int = 4, d: int = 16) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_ToyLayer(d, seed=200 + i) for i in range(n_layers)])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = x
        res = None
        posts = []
        for layer in self.model.layers:
            h, res = layer(h, res)
            posts.append(h + res)
        return h + res, posts


def test_compute_batch_logit_feats_exact_parity():
    torch.manual_seed(42)
    logits = torch.randn(3, 64)
    tok_ids = torch.tensor([5, 19, 63], dtype=torch.long)
    out = _compute_batch_logit_feats(logits, tok_ids).numpy()

    for b in range(3):
        row = logits[b].numpy().astype(np.float64)
        m = np.max(row)
        shifted = row - m
        ex = np.exp(shifted)
        s = np.sum(ex)
        lse = m + np.log(s)
        tok_lp = row[int(tok_ids[b])] - lse
        tok_p = np.exp(max(-40.0, tok_lp))
        probs = ex / s
        ent = np.log(s) - np.dot(probs, shifted)
        top2 = np.sort(row)[-2:]
        margin = abs(top2[1] - top2[0])
        np.testing.assert_allclose(out[b], [tok_lp, ent, margin, tok_p], rtol=1e-5, atol=1e-5)


def test_elenx_fusion_logit_feats_exact_online_offline_parity():
    torch.manual_seed(11)
    d = 16
    tapped = [1, 3]
    mon = ElenxFusionMonitor(
        name="fabrication_guard",
        tapped_layers=tapped,
        d_model=d,
        logit_dim=4,
        category="epistemic",
    )
    mon.net.eval()
    comp = CompositeMonitor([("fabrication_guard", mon, tapped)])

    model = _ToyModel(n_layers=4, d=d)
    rt = VLLMXMonitorRuntime(model, tapped, device="cpu", multi_probe_bank=comp, d_model=d, capture_dtype=torch.float32)
    assert rt.needs_logit_feats is True

    try:
        # Prefill 3 tokens
        x_p = torch.randn(3, d)
        model(x_p)
        rt.on_step_after_forward(
            req_ids=["r1"],
            num_scheduled_tokens_by_req={"r1": 3},
            num_prompt_tokens_by_idx=[3],
            num_computed_before_by_idx=[0],
        )

        # 4 decode steps with real logits -> sampled_token_ids -> next-step decode
        h_seq = []
        lf_seq = []
        for t in range(4):
            logits_t = torch.randn(1, 50)
            tok_t = torch.tensor([[t + 2]], dtype=torch.long)
            rt.record_sampled_logit_feats(["r1"], logits_t, tok_t)
            lf_seq.append(_compute_batch_logit_feats(logits_t, tok_t[:, 0])[0])

            x_d = torch.randn(1, d)
            _, posts = model(x_d)
            h_seq.append(torch.stack([posts[l][0] for l in tapped], dim=0))
            rt.on_step_after_forward(
                req_ids=["r1"],
                num_scheduled_tokens_by_req={"r1": 1},
                num_prompt_tokens_by_idx=[3],
                num_computed_before_by_idx=[3 + t],
            )

        payload = rt.finalize_request("r1")
        assert payload is not None
        online_raw = payload["probes"]["fabrication_guard"]["raw"]

        h_t = torch.stack(h_seq, dim=0)
        lf_t = torch.stack(lf_seq, dim=0)
        offline_raw = mon.offline_score_sequences([h_t], logit_seqs=[lf_t])[0]
        assert abs(online_raw - round(offline_raw, 4)) < 1e-6
    finally:
        rt.uninstall()


def test_mixed_batch_xsteer_isolation_and_clean_reset():
    torch.manual_seed(7)
    d = 16
    tapped = [1, 2]
    mon = ElenxFusionMonitor(name="persona_snark", tapped_layers=tapped, d_model=d, logit_dim=0, category="persona")
    v1 = torch.randn(d)
    v2 = torch.randn(d)
    mon.steer_vectors = {1: v1, 2: v2}
    comp = CompositeMonitor([("persona_snark", mon, tapped)])

    model = _ToyModel(n_layers=4, d=d)
    x_batch = torch.randn(2, d)
    # Reference unsteered forward
    ref_out, _ = model(x_batch)

    rt = VLLMXMonitorRuntime(model, tapped, device="cpu", multi_probe_bank=comp, d_model=d, capture_dtype=torch.float32)
    assert rt.has_steering_vectors is True
    assert rt.describe_monitors()["steerable_monitors"] == ["persona_snark"]

    try:
        # 1. Unsteered step must match reference bit-for-bit
        rt.prepare_step_steering(req_ids=["a", "b"], num_scheduled_tokens=[1, 1], steer_specs_by_req={})
        out_unsteered, _ = model(x_batch)
        torch.testing.assert_close(out_unsteered, ref_out, rtol=0.0, atol=0.0)

        # 2. Mixed batch: req "a" steered (+2.5), req "b" unsteered!
        rt.prepare_step_steering(
            req_ids=["a", "b"],
            num_scheduled_tokens=[1, 1],
            steer_specs_by_req={"a": {"persona_snark": 2.5}},
        )
        out_mixed, _ = model(x_batch)
        # Req "b" (row 1) MUST be bit-for-bit identical to unsteered reference!
        torch.testing.assert_close(out_mixed[1], ref_out[1], rtol=0.0, atol=0.0)
        # Req "a" (row 0) MUST have shifted significantly!
        assert float((out_mixed[0] - ref_out[0]).detach().abs().max()) > 0.5

        # 3. Follow-up unsteered step MUST cleanly zero steer buffers -> bit-for-bit identical!
        rt.prepare_step_steering(req_ids=["a", "b"], num_scheduled_tokens=[1, 1], steer_specs_by_req={})
        out_after, _ = model(x_batch)
        torch.testing.assert_close(out_after, ref_out, rtol=0.0, atol=0.0)
    finally:
        rt.uninstall()


def test_xmonitor_false_fast_bypass():
    torch.manual_seed(3)
    d = 16
    tapped = [1]
    mon = ElenxFusionMonitor(name="fab", tapped_layers=tapped, d_model=d, logit_dim=4)
    comp = CompositeMonitor([("fab", mon, tapped)])
    model = _ToyModel(n_layers=3, d=d)
    rt = VLLMXMonitorRuntime(model, tapped, device="cpu", multi_probe_bank=comp, d_model=d, capture_dtype=torch.float32)

    try:
        x = torch.randn(2, d)
        model(x)
        rt.on_step_after_forward(
            req_ids=["off-1"],
            num_scheduled_tokens_by_req={"off-1": 2},
            num_prompt_tokens_by_idx=[2],
            num_computed_before_by_idx=[0],
            disabled_req_ids={"off-1"},
        )
        assert "off-1" not in rt._req_to_slot
        assert rt.finalize_request("off-1") is None
    finally:
        rt.uninstall()


def test_request_to_sampling_params_xsteer_and_xmonitor_false():
    from pydantic import BaseModel
    from xmonitor_vllm import plugin as vp

    class _FakeSP:
        def __init__(self) -> None:
            self.extra_args: dict[str, Any] | None = None

    class _FakeChatReq(BaseModel):
        model: str = "Qwen3.8-27B"
        cache_salt: str | None = None

        def to_sampling_params(self) -> _FakeSP:
            return _FakeSP()

    vp._patch_protocol_model(_FakeChatReq, field_name="x_monitor", field_type=Any)
    vp._patch_protocol_model(_FakeChatReq, field_name="x_steer", field_type=Any)
    vp._patch_request_to_sampling_params(_FakeChatReq)

    req_steered = _FakeChatReq(model="Qwen3.8-27B", x_steer={"persona_snark": 2.5})
    sp = req_steered.to_sampling_params()
    assert sp.extra_args == {"__x_steer__": {"persona_snark": 2.5}}
    assert req_steered.cache_salt is not None and "xsteer:persona_snark=2.5000" in req_steered.cache_salt

    req_off = _FakeChatReq(model="Qwen3.8-27B", x_monitor=False)
    sp_off = req_off.to_sampling_params()
    assert sp_off.extra_args == {"__x_monitor_disabled__": True}
    assert req_off.cache_salt is None

