# `xmonitor-vllm` — Zero-Edit Residual-Stream Observation Plugin for vLLM V1

Out-of-tree **vLLM V1** plugin (`vllm.general_plugins`) for reading post-layer residual activations and running **any** portable [`xmonitor`](https://github.com/kedarkolluri/xmonitor) classifier, router, or monitor pack live inside unpatched vLLM — with **`torch.compile`**, **`FULL_AND_PIECEWISE` CUDA Graphs**, and **Automatic Prefix Caching (APC)** ON and zero edits to `site-packages/vllm`.

## Reference Stress Tests (NVIDIA GB10)

- **`Qwen3.8-27B` (`vllm 0.22.1`, 34-classifier reference pack, CUDA Graphs ON, `c=8`)**: **`32.03` vs `32.38 tok/s` stock (`+1.08%` overhead, `0.421 ms` readout, `cuda_graph_captured=true`)**.
- **`Qwen3-4B` (`vllm 0.20.1rc1`, 7-classifier pack, `FULL_AND_PIECEWISE` CUDA Graphs ON, `c=8`)**: **`201.58` vs `209.33 tok/s` (`+3.70%`)**, **`0.0000` cold-vs-warm APC drift** (`352/361` tokens cached).

## Key Engineering Features

- `@torch.library.custom_op("xmonitor::vllm_capture_layer", mutates_args=("dst",))` — zero Dynamo graph breaks, zero Inductor DCE, static CUDA Graph capture buffers.
- Automatic isolated `VLLM_CACHE_ROOT` (`<base>/xmonitor/xm_<hash>`) preventing AOT `torch_compile_cache` collisions with stock vLLM.
- Unified mixed-batch routing + atomic `reset_prefix_cache()` sync with `MultiProbeBank`'s two-tier CPU `float32` LRU prefix-anchor cache.
- Zero-schema ZMQ/`msgspec` transport via `EngineCoreOutput.kv_transfer_params["__x_monitor__"]` + TP>1 Worker RPCs.

## Quickstart

```bash
# Install into your existing vLLM V1 environment (zero version conflicts)
pip install --no-deps -e ../xmonitor
pip install --no-deps -e .

xmonitor-vllm status

xmonitor-vllm serve Qwen/Qwen3.8-27B \
  --language-model-only \
  --xmonitor-checkpoint ./open_probe_pack_qwen3_8_27b.pt \
  --xmonitor-layers 15,31,39,47,63 \
  --xmonitor-stream-interval 16 \
  --port 30000
```

```bash
pytest tests -v
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
