# xmonitor-vllm

vLLM V1 plugin that taps post-layer hidden states (`hidden_states + residual`) and scores [xmonitor](https://github.com/computebound/xmonitor) `.pt` classifier packs during generation.

Works with `torch.compile`, `FULL_AND_PIECEWISE` CUDA Graphs, and Automatic Prefix Caching (APC) without modifying `site-packages/vllm`. Emits `x_monitor` on `/v1/chat/completions` (non-streaming and live SSE frames).

## Install

Install into your existing vLLM V1 environment:

```bash
pip install --no-deps \
  git+https://github.com/computebound/xmonitor.git \
  git+https://github.com/computebound/xmonitor-vllm.git
```

## Usage

```bash
xmonitor-vllm status

# Run one or more monitors across arbitrary layer subsets:
xmonitor-vllm serve Qwen/Qwen3.8-27B \
  --language-model-only \
  --xmonitor bank=./bank.pt \
  --xmonitor gru=./my_gru.py:MyGRUMonitor@./gru_weights.pt \
  --xmonitor-stream-interval 16 \
  --port 30000
```

## Implementation

- Registers through `vllm.general_plugins` (and `sitecustomize` autoload via `xmonitor-vllm serve`).
- Captures tapped layer outputs into static GPU buffers via `@torch.library.custom_op("xmonitor::vllm_capture_layer", mutates_args=("dst",))` so Dynamo does not graph-break and Inductor does not eliminate the copy.
- Isolates `VLLM_CACHE_ROOT` by layer/checkpoint hash so AOT `torch_compile_cache` entries never collide with stock vLLM.
- Routes mixed prefill/APC/decode batches into `MultiProbeBank` and syncs `reset_prefix_cache()` (`0.0000` cold-vs-warm APC diff on 4B).
- Carries payloads across ZMQ/`msgspec` via `EngineCoreOutput.kv_transfer_params` (and strips the internal key before returning responses), with Worker RPCs for TP>1.

In 3-block sustained `c=8` benchmarks on `Qwen3.8-27B` BF16 (`vllm 0.22.1`, CUDA Graphs on, NVIDIA GB10, [xmonitor-bench](https://github.com/computebound/xmonitor-bench)): `32.37` (32 probes) and `32.46` (128 probes) vs. `33.08 tok/s` stock (`-1.9%` to `-2.2%`).

## Tests

```bash
pytest tests -v
```

## License

Apache-2.0
