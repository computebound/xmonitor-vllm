"""Verify arbitrary user-defined PyTorch StreamingMonitor models run inside VLLMXMonitorRuntime."""

from __future__ import annotations

import pathlib
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from xmonitor import StreamingMonitor, save_custom_monitor
from xmonitor_vllm.runtime import VLLMXMonitorRuntime, XMonitorVLLMConfig


class _UserCustomGRU(StreamingMonitor):
    def __init__(self, tapped_layers, d_model, device="cpu"):
        self.device = torch.device(device)
        self.tapped_layers = list(tapped_layers)
        self.d_model = int(d_model)
        self.gru = nn.GRU(len(tapped_layers) * d_model, 8, batch_first=True).to(self.device)
        self.head = nn.Linear(8, 1).to(self.device)
        self._h = {}
        self._last = {}
        self._decode_counts = {}

    @torch.inference_mode()
    def on_decode_step(self, slot_ids, h_stacked):
        x = h_stacked.to(self.device, dtype=torch.float32).reshape(len(slot_ids), 1, -1)
        prev = torch.cat([self._h.get(int(s), torch.zeros(1, 1, 8, device=self.device)) for s in slot_ids], dim=1)
        out, h_new = self.gru(x, prev)
        logits = self.head(out.squeeze(1)).squeeze(-1)
        for i, sid in enumerate(slot_ids):
            s = int(sid)
            self._h[s] = h_new[:, i : i + 1, :].contiguous()
            self._last[s] = float(logits[i].item())
            self._decode_counts[s] = self._decode_counts.get(s, 0) + 1

    def build_payload(self, slot_id, *, session_id="", event_type="final", release=True, **kwargs):
        s = int(slot_id)
        val = self._last.get(s, 0.0)
        n = self._decode_counts.get(s, 0)
        if release:
            self.release_slot(s)
        return {"session_id": session_id, "event_type": event_type, "token_index": n, "custom_score": val}

    def release_slot(self, slot_id):
        s = int(slot_id)
        self._h.pop(s, None)
        self._last.pop(s, None)
        self._decode_counts.pop(s, None)

    @classmethod
    def from_checkpoint(cls, ckpt, *, device="cpu"):
        mon = cls(ckpt["tapped_layers"], ckpt["d_model"], device=device)
        mon.gru.load_state_dict(ckpt["state_dict"]["gru"])
        mon.head.load_state_dict(ckpt["state_dict"]["head"])
        return mon


class _FakeLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Linear(d, d, bias=False)

    def forward(self, x):
        return self.w(x), x


class _FakeModel(nn.Module):
    def __init__(self, n_layers=4, d=12):
        super().__init__()
        self.layers = nn.ModuleList([_FakeLayer(d) for _ in range(n_layers)])


def test_vllm_runtime_loads_and_runs_custom_pytorch_monitor(tmp_path: pathlib.Path):
    torch.manual_seed(0)
    d = 12
    mon = _UserCustomGRU([1, 3], d)
    ckpt = tmp_path / "user_gru.pt"
    save_custom_monitor(
        ckpt,
        monitor_class=f"{pathlib.Path(__file__).resolve()}:_UserCustomGRU",
        tapped_layers=[1, 3],
        d_model=d,
        state_dict={"gru": mon.gru.state_dict(), "head": mon.head.state_dict()},
    )

    model = _FakeModel(n_layers=4, d=d)
    cfg = XMonitorVLLMConfig(enabled=True, checkpoint=str(ckpt), stream_interval=2)
    rt = VLLMXMonitorRuntime.from_config(model, cfg, device="cpu", max_num_batched_tokens=64, d_model=d)
    assert rt is not None
    assert rt.tapped_layers == [1, 3]

    try:
        # Prefill 3 tokens
        x = torch.randn(3, d)
        for l in model.layers:
            x, r = l(x)
            x = x + r
        rt.on_step_after_forward(
            req_ids=["r1"],
            num_scheduled_tokens_by_req={"r1": 3},
            num_prompt_tokens_by_idx=[3],
            num_computed_before_by_idx=[0],
        )
        # 2 decode steps
        for step in range(2):
            xd = torch.randn(1, d)
            for l in model.layers:
                xd, r = l(xd)
                xd = xd + r
            rt.on_step_after_forward(
                req_ids=["r1"],
                num_scheduled_tokens_by_req={"r1": 1},
                num_prompt_tokens_by_idx=[3],
                num_computed_before_by_idx=[3 + step],
            )
        assert rt.should_emit_stream_update("r1")
        snap = rt.snapshot_request("r1")
        assert snap["event_type"] == "stream_update" and snap["token_index"] == 2
        fin = rt.finalize_request("r1")
        assert fin["event_type"] == "final" and isinstance(fin["custom_score"], float)
    finally:
        rt.uninstall()


def test_vllm_runtime_loads_multiple_independent_monitors_different_layers(tmp_path: pathlib.Path):
    from xmonitor_vllm.cli import _extract_xmonitor_env

    torch.manual_seed(1)
    d = 12
    m1 = _UserCustomGRU([0, 2], d)
    m2 = _UserCustomGRU([1, 3], d)
    p1 = tmp_path / "m_0_2.pt"
    p2 = tmp_path / "m_1_3.pt"
    cls_spec = f"{pathlib.Path(__file__).resolve()}:_UserCustomGRU"
    save_custom_monitor(p1, monitor_class=cls_spec, tapped_layers=[0, 2], d_model=d, state_dict={"gru": m1.gru.state_dict(), "head": m1.head.state_dict()})
    save_custom_monitor(p2, monitor_class=cls_spec, tapped_layers=[1, 3], d_model=d, state_dict={"gru": m2.gru.state_dict(), "head": m2.head.state_dict()})

    env = _extract_xmonitor_env(["--xmonitor", f"early={p1}", "--xmonitor", f"late={p2}"])
    assert env["XMONITOR_CHECKPOINT"] == f"early={p1},late={p2}"

    model = _FakeModel(n_layers=4, d=d)
    cfg = XMonitorVLLMConfig(enabled=True, checkpoint=env["XMONITOR_CHECKPOINT"], stream_interval=0)
    rt = VLLMXMonitorRuntime.from_config(model, cfg, device="cpu", max_num_batched_tokens=64, d_model=d)
    assert rt is not None
    assert rt.tapped_layers == [0, 1, 2, 3]
    try:
        xd = torch.randn(1, d)
        for l in model.layers:
            xd, r = l(xd)
            xd = xd + r
        rt.on_step_after_forward(
            req_ids=["r2"],
            num_scheduled_tokens_by_req={"r2": 1},
            num_prompt_tokens_by_idx=[0],
            num_computed_before_by_idx=[1],
        )
        fin = rt.finalize_request("r2")
        assert set(fin["monitors"].keys()) == {"early", "late"}
        assert fin["capture_stats"]["tapped_layers"] == [0, 1, 2, 3]
    finally:
        rt.uninstall()


def test_vllm_models_card_and_per_request_filter(tmp_path: pathlib.Path, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from xmonitor_vllm.plugin import _patch_openai_models
    from xmonitor import filter_xmonitor_payload

    pydantic = pytest.importorskip("pydantic")

    d = 12
    m1 = _UserCustomGRU([0, 2], d)
    p1 = tmp_path / "m_0_2.pt"
    cls_spec = f"{pathlib.Path(__file__).resolve()}:_UserCustomGRU"
    save_custom_monitor(p1, monitor_class=cls_spec, tapped_layers=[0, 2], d_model=d, state_dict={"gru": m1.gru.state_dict(), "head": m1.head.state_dict()})
    monkeypatch.setenv("XMONITOR_ENABLE", "1")
    monkeypatch.setenv("XMONITOR_CHECKPOINT", f"early={p1}")

    class ModelCard(pydantic.BaseModel):
        id: str

    class ModelList(pydantic.BaseModel):
        data: list[ModelCard]

    class OpenAIServingModels:
        async def show_available_models(self):
            return ModelList(data=[ModelCard(id="demo-model")])

    _patch_openai_models(SimpleNamespace(OpenAIServingModels=OpenAIServingModels), SimpleNamespace(ModelCard=ModelCard))
    res = asyncio.run(OpenAIServingModels().show_available_models())
    dumped = res.data[0].model_dump()
    assert dumped["id"] == "demo-model"
    assert dumped["x_monitors"]["monitors"][0]["name"] == "early"
    assert dumped["x_monitors"]["tapped_layers"] == [0, 2]

    # Verify per-request filter honors disable & monitor selection
    sample = {"monitors": {"early": {"status": "ok"}, "late": {"status": "ok"}}, "probes": {}, "alerts": [], "warnings": []}
    assert filter_xmonitor_payload(sample, False) is None
    assert list(filter_xmonitor_payload(sample, ["early"])["monitors"].keys()) == ["early"]

