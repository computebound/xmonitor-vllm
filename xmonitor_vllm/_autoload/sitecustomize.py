"""Autoload shim for zero-file-edit `xmonitor-vllm` subprocess injection."""
import os
if os.environ.get("XMONITOR_VLLM_AUTOLOAD", "").strip().lower() in ("1", "true", "yes", "on"):
    try:
        from xmonitor_vllm.plugin import apply_runtime_plugin
        apply_runtime_plugin()
    except Exception as _exc:
        import sys
        print(f"[xmonitor-vllm] Autoload warning: {_exc}", file=sys.stderr)
