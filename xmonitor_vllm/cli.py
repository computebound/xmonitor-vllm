"""`xmonitor-vllm` CLI — Zero-File-Edit Launcher & Status Tool for vLLM V1.

Commands:
  xmonitor-vllm status              Inspect installed vLLM version & plugin registration status
  xmonitor-vllm serve [args...]     Launch `vllm.entrypoints.openai.api_server` with `--enable-xmonitor`
                                    pre-wired across API server, EngineCore, and Worker subprocesses!
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import os
import subprocess
import sys
from pathlib import Path


def cmd_status(_args: argparse.Namespace) -> None:
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        raise SystemExit(
            "ERROR: `vllm` is not installed in this Python environment. Activate your vLLM venv first."
        )
    import vllm

    ver = getattr(vllm, "__version__", "unknown")
    root = Path(spec.origin).resolve().parent
    eps = []
    try:
        ep_group = importlib.metadata.entry_points(group="vllm.general_plugins")
        eps = [ep.name for ep in ep_group]
    except Exception:
        pass
    print(f"vLLM version   : {ver}")
    print(f"vLLM root      : {root}")
    print(f"Plugin entry   : {'REGISTERED' if 'xmonitor' in eps else 'AUTOLOAD-ONLY'} (vllm.general_plugins={eps})")
    print("Zero-edit mode : ENABLED (no files inside site-packages/vllm are modified)")
    print("  Tip: run `xmonitor-vllm serve <model> --xmonitor-checkpoint <pack.pt> --xmonitor-stream-interval 16`")


def _extract_xmonitor_env(extra_args: list[str]) -> dict[str, str]:
    """Pre-parse x_monitor CLI flags into env vars so every spawned vLLM subprocess sees them immediately."""
    env_updates: dict[str, str] = {"XMONITOR_ENABLE": "1"}
    flag_map = {
        "--xmonitor-checkpoint": "XMONITOR_CHECKPOINT",
        "--xmonitor-method": "XMONITOR_METHOD",
        "--xmonitor-layers": "XMONITOR_LAYERS",
        "--xmonitor-stream-interval": "XMONITOR_STREAM_INTERVAL",
        "--xmonitor-abort-probe": "XMONITOR_ABORT_PROBE",
    }
    i = 0
    while i < len(extra_args):
        tok = extra_args[i]
        if tok in flag_map and i + 1 < len(extra_args):
            env_updates[flag_map[tok]] = extra_args[i + 1]
            i += 2
            continue
        matched = False
        for flag, env_k in flag_map.items():
            prefix = flag + "="
            if tok.startswith(prefix):
                env_updates[env_k] = tok[len(prefix) :]
                matched = True
                break
        i += 1 if not matched else 1
    return env_updates


def cmd_serve(_args: argparse.Namespace, extra_vllm_args: list[str]) -> None:
    """Launch vLLM OpenAI API server with x_monitor active across all subprocesses."""
    env = os.environ.copy()
    autoload_dir = str(Path(__file__).resolve().parent / "_autoload")
    pkg_root = str(Path(__file__).resolve().parent.parent.parent)
    prev_pp = env.get("PYTHONPATH", "")
    parts = [autoload_dir, pkg_root] + ([prev_pp] if prev_pp else [])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["XMONITOR_VLLM_AUTOLOAD"] = "1"
    env.update(_extract_xmonitor_env(extra_vllm_args))

    # Support BOTH `xmonitor-vllm serve Qwen/Qwen3-4B ...` (positional model tag)
    # AND `xmonitor-vllm serve --model Qwen/Qwen3-4B ...`!
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
    if "--enable-xmonitor" not in extra_vllm_args:
        cmd.append("--enable-xmonitor")
    cmd.extend(extra_vllm_args)
    print(f"[xmonitor-vllm] Exec: {' '.join(cmd)}", flush=True)
    raise SystemExit(subprocess.call(cmd, env=env))


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="xmonitor-vllm",
        description="Zero-file-edit vLLM V1 plugin launcher & status CLI for read-only `x_monitor` telemetry.",
    )
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Inspect installed vLLM version and x_monitor plugin status")
    sub.add_parser(
        "serve",
        help="Launch vLLM OpenAI API server with x_monitor plugin enabled (passes all remaining flags to vLLM)",
    )

    if len(sys.argv) >= 2 and sys.argv[1] == "serve":
        cmd_serve(argparse.Namespace(), sys.argv[2:])
        return

    args = ap.parse_args()
    if args.command == "status":
        cmd_status(args)


if __name__ == "__main__":
    main()
