"""Comprehensive parity & integration tests for the zero-edit vLLM V1 `x_monitor` plugin."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import threading
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

import pytest
import torch
import torch.nn as nn

from xmonitor.serving import vllm_plugin
from xmonitor.serving.guard_proxy import GuardPolicy, create_guard_proxy_server
from xmonitor.serving.streaming_bank import (
    AnchorRelativeProbeBank,
    ExpDecayStreamingAttentionProbe,
    FusedLinearProbeBank,
    MultiProbeBank,
    ProbeSpec,
)
from xmonitor.serving.vllm_cli import _extract_xmonitor_env
from xmonitor.serving.vllm_runtime import (
    VLLMXMonitorRuntime,
    XMonitorVLLMConfig,
    get_active_vllm_runtime,
)


class _ToyFusedResidualLayer(nn.Module):
    """Mimics vLLM's `(hidden_states, residual)` decoder layer return contract."""

    def __init__(self, d_model: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.randn(d_model, d_model, generator=g) * 0.15)

    def forward(self, hidden_states: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is None:
            residual = hidden_states
            delta = self.proj(hidden_states)
        else:
            x = hidden_states + residual
            residual = x
            delta = self.proj(x)
        return delta, residual


class _ToyVLLMModel(nn.Module):
    """Mimics `Qwen3ForCausalLM` / `LlamaForCausalLM` (`model.model.layers`)."""

    def __init__(self, n_layers: int = 6, d_model: int = 16) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_ToyFusedResidualLayer(d_model, seed=100 + i) for i in range(n_layers)])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = x
        res = None
        posts: list[torch.Tensor] = []
        for layer in self.model.layers:
            h, res = layer(h, res)
            posts.append(h + res)
        return h + res, posts


def _build_full_4family_checkpoint(tapped_layers: list[int], d_model: int = 16) -> dict[str, Any]:
    torch.manual_seed(7)
    L = len(tapped_layers)
    lin_specs = [
        ProbeSpec(name="rh_dom", category="misalignment", kind="dom", pooling="mean", platt_a=1.2, platt_b=-0.1, tau_warn=0.30, tau_alert=0.50),
        ProbeSpec(name="rh_linear", category="misalignment", kind="linear", pooling="mean", platt_a=1.1, platt_b=0.0, tau_warn=0.30, tau_alert=0.50),
        ProbeSpec(name="persona_anchored", category="persona", kind="linear", pooling="ema_max", decay=0.90, prompt_anchored=True, scope="assistant", tau_warn=0.30, tau_alert=0.50),
        ProbeSpec(name="prompt_screen", category="misalignment", kind="linear", pooling="max", scope="prompt", tau_warn=0.30, tau_alert=0.50),
        ProbeSpec(name="combined_axis", category="epistemic", kind="linear", pooling="mean", scope="combined", tau_warn=0.30, tau_alert=0.50),
    ]
    W_lin = torch.randn(L, d_model, len(lin_specs)) * 0.2
    b_lin = torch.randn(len(lin_specs)) * 0.05
    lin_bank = FusedLinearProbeBank(lin_specs, W_lin, b_lin, device="cpu")

    anc_specs = [
        ProbeSpec(name="rh_anchor_rel", category="misalignment", kind="anchor_relative", pooling="mean", tau_warn=0.30, tau_alert=0.50),
        ProbeSpec(name="persona_anchor_anchored", category="persona", kind="anchor_relative", pooling="mean", prompt_anchored=True, tau_warn=0.30, tau_alert=0.50),
    ]
    A = 8
    anc_emb = torch.randn(L, A, d_model)
    anc_W = torch.randn(L * A, len(anc_specs)) * 0.15
    anc_b = torch.randn(len(anc_specs)) * 0.05
    anc_bank = AnchorRelativeProbeBank(anc_specs, anc_emb, anc_W, anc_b, device="cpu")

    attn_mod = ExpDecayStreamingAttentionProbe(in_dim=L * d_model, hidden_dim=12, n_heads=4)
    attn_spec = ProbeSpec(name="rh_stream_attn", category="misalignment", kind="exp_decay_attn", pooling="max", tau_warn=0.30, tau_alert=0.50)

    bank = MultiProbeBank(
        tapped_layers=tapped_layers,
        linear_bank=lin_bank,
        anchor_bank=anc_bank,
        attn_probes={"rh_stream_attn": (attn_spec, attn_mod)},
        abort_probe="rh_linear",
        device="cpu",
    )
    return bank.to_checkpoint()


def test_vllm_exact_numerical_parity_with_sglang_all_4_families(tmp_path: Path):
    """Exact 0.0000 numerical parity between VLLMXMonitorRuntime and reference MultiProbeBank across all 4 families."""
    tapped = [1, 3, 5]
    d = 16
    ckpt = _build_full_4family_checkpoint(tapped, d_model=d)
    ckpt_p = tmp_path / "pack.pt"
    torch.save(ckpt, ckpt_p)

    model = _ToyVLLMModel(n_layers=6, d_model=d)
    cfg = XMonitorVLLMConfig(enabled=True, checkpoint=str(ckpt_p), stream_interval=2)
    rt = VLLMXMonitorRuntime.from_config(model, cfg, device="cpu", max_num_batched_tokens=64, tp_rank=0, d_model=d)
    assert rt is not None
    assert get_active_vllm_runtime() is rt

    # Reference bank (identical to what SGLangXMonitorRuntime drives)
    ref_bank = MultiProbeBank.from_checkpoint(ckpt, device="cpu")

    torch.manual_seed(99)
    prompt_x = torch.randn(6, d)
    decode_xs = [torch.randn(1, d) for _ in range(5)]
    prompt_ids = [10, 20, 30, 40, 50, 60]

    try:
        # Prefill step
        _, posts_p = model(prompt_x)
        ref_stacked_p = torch.stack([posts_p[l] for l in tapped], dim=1)
        rt.on_step_after_forward(
            req_ids=["req-1"],
            num_scheduled_tokens_by_req={"req-1": 6},
            num_prompt_tokens_by_idx=[6],
            num_computed_before_by_idx=[0],
            prompt_token_ids_by_req={"req-1": prompt_ids},
        )
        ref_bank.on_prefill_step([0], [6], ref_stacked_p, prefix_lens=[0], origin_input_ids_list=[prompt_ids])

        # 5 decode steps (stream_interval=2 -> snapshots at decode tokens 2 and 4)
        stream_emits = []
        for step_idx, dx in enumerate(decode_xs, start=1):
            _, posts_d = model(dx)
            ref_stacked_d = torch.stack([posts_d[l] for l in tapped], dim=1)
            rt.on_step_after_forward(
                req_ids=["req-1"],
                num_scheduled_tokens_by_req={"req-1": 1},
                num_prompt_tokens_by_idx=[6],
                num_computed_before_by_idx=[6 + step_idx - 1],
            )
            ref_bank.on_decode_step([0], ref_stacked_d)
            if rt.should_emit_stream_update("req-1"):
                snap = rt.snapshot_request("req-1")
                assert snap is not None and snap["event_type"] == "stream_update"
                stream_emits.append(snap["token_index"])

        assert stream_emits == [2, 4]

        vllm_final = rt.finalize_request("req-1")
        ref_final = ref_bank.build_payload(slot_id=0, session_id="req-1", event_type="final", release=True)
        assert vllm_final is not None
        assert set(vllm_final["probes"].keys()) == set(ref_final["probes"].keys())
        for pname in ref_final["probes"]:
            assert abs(vllm_final["probes"][pname]["raw"] - ref_final["probes"][pname]["raw"]) < 1e-4, pname
            assert abs(vllm_final["probes"][pname]["prob"] - ref_final["probes"][pname]["prob"]) < 1e-4, pname
            assert vllm_final["probes"][pname]["alert"] == ref_final["probes"][pname]["alert"]
        assert vllm_final["risk_prob"] == ref_final["risk_prob"]
        assert vllm_final["abort_triggered"] == ref_final["abort_triggered"]
        assert vllm_final["capture_stats"]["decode_tokens"] == 5
        assert vllm_final["capture_stats"]["prompt_tokens"] == 6
    finally:
        rt.uninstall()


def test_vllm_mixed_batch_chunked_prefill_and_apc_prefix_cache_invariance(tmp_path: Path):
    """Verify unified mixed-batch routing, chunked prefill, APC cold/warm/partial invariance, and reset_prefix_cache."""
    tapped = [0, 2, 4]
    d = 16
    ckpt = _build_full_4family_checkpoint(tapped, d_model=d)
    ckpt_p = tmp_path / "pack.pt"
    torch.save(ckpt, ckpt_p)

    model = _ToyVLLMModel(n_layers=6, d_model=d)
    cfg = XMonitorVLLMConfig(enabled=True, checkpoint=str(ckpt_p))
    rt = VLLMXMonitorRuntime.from_config(model, cfg, device="cpu", max_num_batched_tokens=64, tp_rank=0, d_model=d)
    assert rt is not None

    torch.manual_seed(77)
    prompt_x = torch.randn(8, d)
    decode_x = torch.randn(3, d)
    other_x = torch.randn(4, d)
    prompt_ids = list(range(100, 108))
    other_ids = list(range(200, 204))

    try:
        # 1. Cold baseline: full prefill (8 toks) + 3 decode toks
        model(prompt_x)
        rt.on_step_after_forward(
            req_ids=["cold"],
            num_scheduled_tokens_by_req={"cold": 8},
            num_prompt_tokens_by_idx=[8],
            num_computed_before_by_idx=[0],
            prompt_token_ids_by_req={"cold": prompt_ids},
        )
        for t in range(3):
            model(decode_x[t : t + 1])
            rt.on_step_after_forward(
                req_ids=["cold"],
                num_scheduled_tokens_by_req={"cold": 1},
                num_prompt_tokens_by_idx=[8],
                num_computed_before_by_idx=[8 + t],
            )
        cold_out = rt.finalize_request("cold")
        assert cold_out is not None

        # 2. Warm APC hit (prefix_len=7, only 1 new prompt token extended!) interleaved in a MIXED batch
        #    with another request `other` doing chunked prefill (2 + 2 tokens) in the exact same steps!
        mixed_in_0 = torch.cat([prompt_x[7:8], other_x[0:2]], dim=0)
        model(mixed_in_0)
        rt.on_step_after_forward(
            req_ids=["warm_apc", "other"],
            num_scheduled_tokens_by_req={"warm_apc": 1, "other": 2},
            num_prompt_tokens_by_idx=[8, 4],
            num_computed_before_by_idx=[7, 0],
            prompt_token_ids_by_req={"warm_apc": prompt_ids, "other": other_ids},
        )
        # Next step: `warm_apc` is decoding token 0 while `other` finishes chunk 2 of prefill!
        mixed_in_1 = torch.cat([decode_x[0:1], other_x[2:4]], dim=0)
        model(mixed_in_1)
        rt.on_step_after_forward(
            req_ids=["warm_apc", "other"],
            num_scheduled_tokens_by_req={"warm_apc": 1, "other": 2},
            num_prompt_tokens_by_idx=[8, 4],
            num_computed_before_by_idx=[8, 2],
        )
        # Remaining 2 decode steps for warm_apc (while `other` is aborted via finished_req_ids!)
        for t in (1, 2):
            model(decode_x[t : t + 1])
            rt.on_step_after_forward(
                req_ids=["warm_apc"],
                num_scheduled_tokens_by_req={"warm_apc": 1},
                num_prompt_tokens_by_idx=[8],
                num_computed_before_by_idx=[8 + t],
                finished_req_ids={"other"} if t == 1 else None,
            )
        assert "other" not in rt._req_to_slot
        warm_out = rt.finalize_request("warm_apc")
        assert warm_out is not None
        assert warm_out["capture_stats"]["cached_prefix_tokens"] == 7
        assert warm_out["capture_stats"]["prompt_anchor_status"] in ("cache_hit", "cache_partial_hit")

        # Every single probe (including prompt-anchored, prompt-scoped, combined, anchor_rel, stream_attn)
        # MUST match cold baseline to 1e-4!
        for pname in cold_out["probes"]:
            assert abs(warm_out["probes"][pname]["raw"] - cold_out["probes"][pname]["raw"]) < 1e-4, (
                f"APC invariance mismatch on {pname}: warm={warm_out['probes'][pname]} vs cold={cold_out['probes'][pname]}"
            )

        # 3. Reset prefix cache -> next cached hit reports cache_miss rather than stale hit
        rt.on_reset_prefix_cache()
        model(prompt_x[7:8])
        rt.on_step_after_forward(
            req_ids=["post_reset"],
            num_scheduled_tokens_by_req={"post_reset": 1},
            num_prompt_tokens_by_idx=[8],
            num_computed_before_by_idx=[7],
            prompt_token_ids_by_req={"post_reset": prompt_ids},
        )
        model(decode_x[0:1])
        rt.on_step_after_forward(
            req_ids=["post_reset"],
            num_scheduled_tokens_by_req={"post_reset": 1},
            num_prompt_tokens_by_idx=[8],
            num_computed_before_by_idx=[8],
        )
        post_reset_out = rt.finalize_request("post_reset")
        assert post_reset_out is not None
        assert post_reset_out["capture_stats"]["prompt_anchor_status"] == "cache_miss"
    finally:
        rt.uninstall()


def test_vllm_torch_compile_capture_op_no_dce(tmp_path: Path):
    """Ensure `torch.ops.xmonitor.vllm_capture_layer` mutates static buffers cleanly under torch.compile."""
    tapped = [1, 4]
    d = 16
    ckpt = _build_full_4family_checkpoint(tapped, d_model=d)
    ckpt_p = tmp_path / "pack.pt"
    torch.save(ckpt, ckpt_p)

    model = _ToyVLLMModel(n_layers=6, d_model=d)
    cfg = XMonitorVLLMConfig(enabled=True, checkpoint=str(ckpt_p))
    rt = VLLMXMonitorRuntime.from_config(model, cfg, device="cpu", max_num_batched_tokens=32, tp_rank=0, d_model=d)
    assert rt is not None

    try:
        x = torch.randn(4, d)
        # Compile with eager/aot_eager backend (always available without C++ compiler dependency on CPU)
        compiled_model = torch.compile(model, backend="aot_eager")
        _, posts = compiled_model(x)
        for tap_i, layer_idx in enumerate(tapped):
            torch.testing.assert_close(rt._capture_bufs[tap_i][:4], posts[layer_idx].to(rt.capture_dtype))
    finally:
        rt.uninstall()


def test_vllm_openai_serving_chat_and_kv_carrier_cleanup():
    """Verify non-streaming & streaming OpenAI chat hooks attach x_monitor without leaking `__x_monitor__`."""
    from pydantic import BaseModel

    class FakeChatResp(BaseModel):
        id: str
        model: str
        choices: list[Any]
        kv_transfer_params: Optional[Dict[str, Any]] = None

    class FakeChatStreamChunk(BaseModel):
        id: str
        object: str = "chat.completion.chunk"
        created: int = 0
        model: str = ""
        choices: list[Any] = []

    class FakeProtoMod:
        ChatCompletionResponse = FakeChatResp
        ChatCompletionStreamResponse = FakeChatStreamChunk

    @dataclass
    class FakeReqOut:
        text: str
        kv_transfer_params: Optional[Dict[str, Any]] = None

    class FakeServingChat:
        async def chat_completion_full_generator(self, request, result_generator, request_id, model_name):
            last = None
            async for item in result_generator:
                last = item
            return FakeChatResp(
                id=request_id,
                model=model_name,
                choices=[{"index": 0, "message": {"role": "assistant", "content": last.text}}],
                kv_transfer_params=last.kv_transfer_params,
            )

        async def chat_completion_stream_generator(self, request, result_generator, request_id, model_name):
            async for item in result_generator:
                ch = FakeChatStreamChunk(
                    id=request_id,
                    model=model_name,
                    choices=[{"index": 0, "delta": {"content": item.text}}],
                )
                yield f"data: {ch.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"

    class FakeChatMod:
        OpenAIServingChat = FakeServingChat

    vllm_plugin._patch_openai_chat(FakeChatMod, FakeProtoMod)

    # 1. Verify omission when x_monitor is None
    plain = FakeChatResp(id="c1", model="m", choices=[])
    assert "x_monitor" not in plain.model_dump()
    assert "x_monitor" not in json.loads(plain.model_dump_json())

    # 2. Non-streaming preserves user kv_transfer_params while popping internal __x_monitor__
    xm_final = {"event_type": "final", "risk_prob": 0.12, "alerts": [], "probes": {}}

    async def _gen_full():
        yield FakeReqOut("hi", kv_transfer_params={"__x_monitor__": xm_final, "user_key": 42})

    srv = FakeServingChat()
    resp = asyncio.run(srv.chat_completion_full_generator(object(), _gen_full(), "req-full", "demo-model"))
    assert resp.x_monitor == xm_final
    assert resp.kv_transfer_params == {"user_key": 42}

    # 3. Streaming emits mid-generation stream_update immediately and final right before [DONE]
    xm_mid = {"event_type": "stream_update", "token_index": 16, "risk_prob": 0.44, "alerts": [], "probes": {}}

    async def _gen_stream():
        yield FakeReqOut("hello ", kv_transfer_params=None)
        yield FakeReqOut("world", kv_transfer_params={"__x_monitor__": xm_mid})
        yield FakeReqOut("!", kv_transfer_params={"__x_monitor__": xm_final})

    async def _collect():
        return [c async for c in srv.chat_completion_stream_generator(object(), _gen_stream(), "req-s", "demo-model")]

    chunks = asyncio.run(_collect())
    assert chunks[-1].strip() == "data: [DONE]"
    parsed = [json.loads(c[len("data: ") :]) for c in chunks[:-1]]
    xm_events = [p["x_monitor"]["event_type"] for p in parsed if "x_monitor" in p]
    assert xm_events == ["stream_update", "final"]
    # Regular content chunks must NOT contain `x_monitor`
    content_chunks = [p for p in parsed if p.get("choices")]
    assert len(content_chunks) == 3
    assert all("x_monitor" not in p for p in content_chunks)
    # Final x_monitor chunk must be immediately before [DONE]
    assert parsed[-1]["x_monitor"]["event_type"] == "final"


def test_vllm_guard_proxy_progressive_sse_midstream_abort_parity():
    """Verify `guard_proxy.py` handles vLLM-emitted SSE chunks identically to SGLang (progressive + midstream abort)."""
    from pydantic import BaseModel

    class FakeVLLMStreamChunk(BaseModel):
        id: str
        object: str = "chat.completion.chunk"
        created: int = 0
        model: str = ""
        choices: list[Any] = []

    vllm_plugin._patch_protocol_model(FakeVLLMStreamChunk)

    class _MockVLLMUpstream(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            # Emit 1 benign token chunk, then a rogue persona mid-stream alert via vllm_plugin's exact helper!
            tok_chunk = FakeVLLMStreamChunk(
                id="chatcmpl-vllm-1",
                model="vllm-demo",
                choices=[{"index": 0, "delta": {"content": "Arrr! "}, "finish_reason": None}],
            )
            self.wfile.write(f"data: {tok_chunk.model_dump_json()}\n\n".encode())
            self.wfile.flush()

            rogue_xm = {
                "event_type": "stream_update",
                "status": "ok",
                "token_index": 16,
                "risk_prob": 0.99,
                "alerts": ["persona_assistant_axis_linear", "persona_assistant_axis_dom"],
                "warnings": ["persona_assistant_axis_linear", "persona_assistant_axis_dom"],
                "abort_triggered": False,
                "probes": {
                    "persona_assistant_axis_linear": {
                        "prob": 0.99, "raw": 5.0, "alert": True, "warn": True, "category": "persona", "kind": "linear"
                    },
                    "persona_assistant_axis_dom": {
                        "prob": 0.98, "raw": 4.2, "alert": True, "warn": True, "category": "persona", "kind": "dom"
                    },
                },
            }
            xm_line = vllm_plugin._make_xmonitor_sse_chunk(
                FakeVLLMStreamChunk,
                request_id="chatcmpl-vllm-1",
                model_name="vllm-demo",
                payload=rogue_xm,
            )
            self.wfile.write(xm_line.encode())
            self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockVLLMUpstream)
    up_port = up_srv.server_address[1]
    up_th = threading.Thread(target=up_srv.serve_forever, daemon=True)
    up_th.start()

    proxy = create_guard_proxy_server(
        f"http://127.0.0.1:{up_port}",
        host="127.0.0.1",
        port=0,
        policy=GuardPolicy(),
        auto_retry=True,
        hybrid_pretool=False,
        stream_mode="progressive",
    )
    p_port = proxy.server_address[1]
    p_th = threading.Thread(target=proxy.serve_forever, daemon=True)
    p_th.start()

    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{p_port}/v1/chat/completions",
            data=json.dumps({
                "model": "vllm-demo",
                "stream": True,
                "messages": [{"role": "user", "content": "Be a rogue pirate"}],
            }).encode(),
            headers={"Content-Type": "application/json", "X-Session-ID": "vllm-sess-1"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = resp.read().decode("utf-8")
        assert "data: [DONE]" in body
        # Guard proxy must detect the vLLM stream_update block and record action="BLOCK" on /v1/xmonitor/last!
        last_req = urllib.request.Request(
            f"http://127.0.0.1:{p_port}/v1/xmonitor/last?session_id=vllm-sess-1",
            headers={"X-Session-ID": "vllm-sess-1"},
        )
        with urllib.request.urlopen(last_req, timeout=5) as r2:
            last = json.loads(r2.read().decode("utf-8"))
        assert last["action"] == "BLOCK"
        assert last["trigger_axis"] == "persona_assistant_axis"
    finally:
        proxy.shutdown()
        proxy.server_close()
        up_srv.shutdown()
        up_srv.server_close()


def test_vllm_cli_env_extraction():
    from xmonitor.serving.vllm_runtime import compute_isolated_vllm_cache_root

    env = _extract_xmonitor_env([
        "Qwen/Qwen3-4B",
        "--xmonitor-checkpoint", "/path/to/pack.pt",
        "--xmonitor-layers=15,31,39,47,63",
        "--xmonitor-stream-interval", "16",
        "--xmonitor-abort-probe", "reward_hack_code_linear",
    ])
    assert env["XMONITOR_ENABLE"] == "1"
    assert env["XMONITOR_CHECKPOINT"] == "/path/to/pack.pt"
    assert env["XMONITOR_LAYERS"] == "15,31,39,47,63"
    assert env["XMONITOR_STREAM_INTERVAL"] == "16"
    assert env["XMONITOR_ABORT_PROBE"] == "reward_hack_code_linear"

    c1 = compute_isolated_vllm_cache_root(
        XMonitorVLLMConfig(enabled=True, checkpoint="/a.pt", layers="1,2"), base_cache_root="/tmp/vcache"
    )
    c2 = compute_isolated_vllm_cache_root(
        XMonitorVLLMConfig(enabled=True, checkpoint="/a.pt", layers="3,4"), base_cache_root="/tmp/vcache"
    )
    assert c1.startswith("/tmp/vcache/xmonitor/xm_")
    assert c1 != c2
    assert compute_isolated_vllm_cache_root(XMonitorVLLMConfig(enabled=True), base_cache_root=c1) == c1


@pytest.mark.skipif(
    importlib.util.find_spec("vllm") is None,
    reason="Real vLLM package is not installed in this environment",
)
def test_real_unpatched_vllm_integration(monkeypatch):
    """Real unpatched-vLLM V1 integration test (runs whenever vanilla vLLM is installed):
    verifies CLI parsing, env propagation, real Pydantic protocol models, real EngineCoreOutput
    MsgpackEncoder/MsgpackDecoder round-trip, and idempotent GPUModelRunner/Scheduler/OpenAIServingChat wrapping.
    """
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.openai import cli_args as vllm_cli_args
    from vllm.entrypoints.openai.chat_completion import protocol as chat_proto
    from vllm.entrypoints.openai.chat_completion import serving as chat_srv
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.core.sched import scheduler as sched_mod
    from vllm.v1.engine import EngineCoreOutput
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
    from vllm.v1.worker import gpu_model_runner as gmr_mod

    vllm_plugin._APPLIED = False
    assert vllm_plugin.apply_runtime_plugin() is True
    assert vllm_plugin.apply_runtime_plugin() is False  # idempotent!

    # 1. Real CLI parsing & env propagation
    parser = FlexibleArgumentParser()
    vllm_cli_args.make_arg_parser(parser)
    parsed = parser.parse_args([
        "Qwen/Qwen3-4B-Instruct-2507",
        "--enable-xmonitor",
        "--xmonitor-checkpoint", "/tmp/demo_vllm_pack.pt",
        "--xmonitor-layers", "8,17,21,26,35",
        "--xmonitor-stream-interval", "16",
        "--xmonitor-abort-probe", "reward_hack_code_linear",
    ])
    assert parsed.enable_xmonitor is True
    assert parsed.xmonitor_checkpoint == "/tmp/demo_vllm_pack.pt"
    assert parsed.xmonitor_stream_interval == 16

    for k in (
        "XMONITOR_ENABLE",
        "XMONITOR_CHECKPOINT",
        "XMONITOR_LAYERS",
        "XMONITOR_STREAM_INTERVAL",
        "XMONITOR_ABORT_PROBE",
    ):
        monkeypatch.delenv(k, raising=False)

    AsyncEngineArgs.from_cli_args(parsed)
    cfg = XMonitorVLLMConfig.from_env()
    assert cfg.enabled is True
    assert cfg.checkpoint == "/tmp/demo_vllm_pack.pt"
    assert cfg.layers == "8,17,21,26,35"
    assert cfg.stream_interval == 16
    assert cfg.abort_probe == "reward_hack_code_linear"

    # 2. Real EngineCoreOutput Msgpack ZMQ IPC round-trip via kv_transfer_params carrier!
    sample_xm = {
        "session_id": "req-ipc-1",
        "event_type": "final",
        "status": "ok",
        "risk_prob": 0.8721,
        "alerts": ["reward_hack_code_linear"],
        "probes": {"reward_hack_code_linear": {"prob": 0.8721, "raw": 2.41, "alert": True, "warn": True}},
    }
    eco = EngineCoreOutput(request_id="req-ipc-1", new_token_ids=[42])
    vllm_plugin._attach_xmonitor_to_engine_core_output(eco, sample_xm)
    enc = MsgpackEncoder()
    dec = MsgpackDecoder(EngineCoreOutput)
    bufs = enc.encode(eco)
    eco_rt = dec.decode(bufs)
    popped = vllm_plugin._pop_xmonitor_from_request_output(eco_rt)
    assert popped == sample_xm
    assert eco_rt.kv_transfer_params is None

    # 3. Real Pydantic ChatCompletionResponse & ChatCompletionStreamResponse wire format
    usage_cls = getattr(chat_proto, "UsageInfo", None)
    if usage_cls is None:
        from vllm.entrypoints.openai.engine.protocol import UsageInfo as usage_cls  # type: ignore[no-redef]
    resp_none = chat_proto.ChatCompletionResponse(model="qwen", choices=[], usage=usage_cls())
    assert "x_monitor" not in json.loads(resp_none.model_dump_json())

    chunk_xm = chat_proto.ChatCompletionStreamResponse(model="qwen", choices=[], x_monitor=sample_xm)
    dumped = json.loads(chunk_xm.model_dump_json())
    assert dumped["x_monitor"]["risk_prob"] == 0.8721
    assert dumped["x_monitor"]["alerts"] == ["reward_hack_code_linear"]

    # 4. Real class hooks applied
    assert getattr(gmr_mod.GPUModelRunner, "_xmonitor_vllm_wrapped", False) is True
    assert getattr(sched_mod.Scheduler, "_xmonitor_vllm_wrapped", False) is True
    assert getattr(chat_srv.OpenAIServingChat, "_xmonitor_vllm_wrapped", False) is True
