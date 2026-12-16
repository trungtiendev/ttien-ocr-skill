"""Cross-platform CLI wrapper for Chandra OCR 2 using local llama.cpp GGUF models."""

from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import catalog  # noqa: E402
import setup_env  # noqa: E402

SUBCOMMANDS = {"run", "models", "download", "switch", "server", "doctor"}


def _state_file(data_dir: Path) -> Path:
    return data_dir / "llama-server.state.json"


def _log_file(data_dir: Path) -> Path:
    return data_dir / "llama-server.log"


def _read_state(data_dir: Path) -> dict[str, Any] | None:
    path = _state_file(data_dir)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_state(data_dir: Path, state: dict[str, Any]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    _state_file(data_dir).write_text(json.dumps(state, indent=2), encoding="utf-8")


def _clear_state(data_dir: Path) -> None:
    path = _state_file(data_dir)
    if path.exists():
        try:
            path.unlink()
        except OSError:
            pass


def _is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if setup_env.is_windows():
        res = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return str(pid) in res.stdout and "No tasks are running" not in res.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _kill_pid(pid: int) -> bool:
    if not _is_pid_running(pid):
        return False
    if setup_env.is_windows():
        res = subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return res.returncode == 0
    try:
        os.kill(pid, signal.SIGTERM)
        for _ in range(20):
            if not _is_pid_running(pid):
                return True
            time.sleep(0.25)
        os.kill(pid, signal.SIGKILL)
        return True
    except OSError:
        return False


def check_server_health(port: int, timeout: float = 2.0) -> bool:
    base = f"http://127.0.0.1:{port}"
    for path in ("/health", "/v1/models"):
        try:
            req = urllib.request.Request(f"{base}{path}")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            continue
    return False


def _tail_log(log_path: Path, lines: int = 30) -> str:
    if not log_path.is_file():
        return "(no log file)"
    try:
        all_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(all_lines[-lines:])
    except Exception as exc:
        return f"(unable to read log: {exc})"


def _require_configured(cfg: dict[str, str]) -> None:
    missing: list[str] = []
    for key in ("TTIEN_OCR_CHANDRA_BIN", "TTIEN_OCR_LLAMA_SERVER", "TTIEN_OCR_MODEL_PATH", "TTIEN_OCR_MMPROJ_PATH"):
        val = cfg.get(key, "").strip()
        if not val or not Path(val).exists():
            missing.append(f"{key}={val or '<unset>'}")
    if missing:
        setup_script = SCRIPT_DIR / "setup_env.py"
        raise RuntimeError(
            "ttien-ocr-skill is not fully configured or files are missing:\n"
            + "\n".join(f"  - {m}" for m in missing)
            + f"\nRun setup first:\n  python \"{setup_script}\""
        )


def start_llama_server(
    cfg: dict[str, str],
    model_path: Path,
    mmproj_path: Path,
    quant: str,
    mmproj: str,
    ctx: int,
    ngl: int,
    reasoning: str,
    port: int,
    quiet_stdout: bool = False,
) -> dict[str, Any]:
    """Start llama-server in the background and wait until /health is ready."""
    log_stream = sys.stderr if quiet_stdout else sys.stdout
    data_dir = Path(cfg.get("TTIEN_OCR_DATA_DIR") or (Path.home() / ".ttien-ocr"))
    data_dir.mkdir(parents=True, exist_ok=True)
    llama_server = Path(cfg["TTIEN_OCR_LLAMA_SERVER"])
    log_path = _log_file(data_dir)

    cmd = [
        str(llama_server),
        "-m", str(model_path),
        "--mmproj", str(mmproj_path),
        "-c", str(ctx),
        "-ngl", str(ngl),
        "--jinja",
        "--reasoning", reasoning,
        "--image-min-tokens", "1024",
        "--alias", catalog.DEFAULT_MODEL_ALIAS,
        "--port", str(port),
        "--host", "127.0.0.1",
    ]

    print(
        f"[ttien-ocr] Starting llama-server ({quant}, mmproj={mmproj}, ngl={ngl}, ctx={ctx}) on 127.0.0.1:{port} ...",
        file=log_stream,
        flush=True,
    )

    popen_kwargs: dict[str, Any] = {
        "cwd": str(llama_server.parent),
        "stdin": subprocess.DEVNULL,
    }
    if setup_env.is_windows():
        DETACHED_PROCESS = 0x00000008
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        CREATE_NO_WINDOW = 0x08000000
        popen_kwargs["creationflags"] = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    else:
        popen_kwargs["start_new_session"] = True

    with open(log_path, "w", encoding="utf-8", errors="replace") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, **popen_kwargs)

    deadline = time.monotonic() + 240.0
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = _tail_log(log_path, 30)
            raise RuntimeError(
                f"llama-server exited unexpectedly with code {rc}.\n"
                f"Log ({log_path}):\n{tail}"
            )
        if check_server_health(port, timeout=2.0):
            state = {
                "pid": proc.pid,
                "port": port,
                "quant": quant,
                "mmproj": mmproj,
                "model_path": str(model_path),
                "mmproj_path": str(mmproj_path),
                "ctx": ctx,
                "ngl": ngl,
                "reasoning": reasoning,
                "started_at": time.time(),
            }
            _write_state(data_dir, state)
            print(f"[ttien-ocr] llama-server READY (PID {proc.pid})", file=log_stream, flush=True)
            return state
        time.sleep(1.5)

    _kill_pid(proc.pid)
    tail = _tail_log(log_path, 30)
    raise RuntimeError(
        f"llama-server did not become ready on port {port} within 240s.\nLog ({log_path}):\n{tail}"
    )


def stop_llama_server(cfg: dict[str, str], quiet_stdout: bool = False) -> bool:
    """Stop tracked llama-server process if running."""
    log_stream = sys.stderr if quiet_stdout else sys.stdout
    data_dir = Path(cfg.get("TTIEN_OCR_DATA_DIR") or (Path.home() / ".ttien-ocr"))
    state = _read_state(data_dir)
    if not state or not state.get("pid"):
        _clear_state(data_dir)
        return False

    pid = int(state["pid"])
    stopped = _kill_pid(pid)
    _clear_state(data_dir)
    if stopped:
        print(f"[ttien-ocr] Stopped llama-server (PID {pid})", file=log_stream, flush=True)
    return stopped


def ensure_server_running(
    cfg: dict[str, str],
    model_path: Path,
    mmproj_path: Path,
    quant: str,
    mmproj: str,
    ctx: int,
    ngl: int,
    reasoning: str,
    port: int,
    quiet_stdout: bool = False,
) -> dict[str, Any]:
    """Reuse healthy matching server, or restart if quant/settings changed."""
    data_dir = Path(cfg.get("TTIEN_OCR_DATA_DIR") or (Path.home() / ".ttien-ocr"))
    state = _read_state(data_dir)
    is_healthy = check_server_health(port, timeout=1.5)

    if is_healthy and state and _is_pid_running(int(state.get("pid", 0))):
        same_model = (
            Path(state.get("model_path", "")).resolve() == model_path.resolve()
            and Path(state.get("mmproj_path", "")).resolve() == mmproj_path.resolve()
            and int(state.get("ctx", ctx)) == ctx
            and str(state.get("reasoning", reasoning)) == reasoning
        )
        if same_model:
            return state
        stop_llama_server(cfg, quiet_stdout=quiet_stdout)
        time.sleep(0.5)
    elif is_healthy and not state:
        # External server already listening on port
        return {"pid": None, "port": port, "quant": quant, "external": True}

    return start_llama_server(
        cfg=cfg,
        model_path=model_path,
        mmproj_path=mmproj_path,
        quant=quant,
        mmproj=mmproj,
        ctx=ctx,
        ngl=ngl,
        reasoning=reasoning,
        port=port,
        quiet_stdout=quiet_stdout,
    )


def build_chandra_command(
    chandra_bin: str | Path,
    input_path: str | Path,
    output_path: str | Path | None,
    port: int,
    model_alias: str = catalog.DEFAULT_MODEL_ALIAS,
    api_key: str = "EMPTY",
    stdout_mode: bool = False,
    page_range: str | None = None,
    recursive: bool = False,
    no_images: bool = False,
    include_headers_footers: bool = False,
    no_html: bool = False,
    no_chunks: bool = False,
    paginate_output: bool = False,
    batch_size: int | None = None,
    max_workers: int | None = None,
    max_output_tokens: int | None = None,
) -> list[str]:
    """Construct the chandra CLI invocation list."""
    cmd = [str(chandra_bin), str(input_path)]
    if output_path is not None and not stdout_mode:
        cmd.append(str(output_path))

    cmd.extend([
        "--method", "vllm",
        "--vllm-api-base", f"http://127.0.0.1:{port}/v1",
        "--vllm-model-name", model_alias,
        "--vllm-api-key", api_key,
    ])

    if stdout_mode:
        cmd.append("--stdout")
    if page_range:
        cmd.extend(["--page-range", page_range])
    if recursive:
        cmd.append("--recursive")
    if no_images:
        cmd.append("--no-images")
    if include_headers_footers:
        cmd.append("--include-headers-footers")
    if no_html:
        cmd.append("--no-html")
    if no_chunks:
        cmd.append("--no-chunks")
    if paginate_output:
        cmd.append("--paginate-output")
    if batch_size is not None:
        cmd.extend(["--batch-size", str(batch_size)])
    if max_workers is not None:
        cmd.extend(["--max-workers", str(max_workers)])
    if max_output_tokens is not None:
        cmd.extend(["--max-output-tokens", str(max_output_tokens)])

    return cmd


def _resolve_model_selection(
    cfg: dict[str, str],
    quant_override: str | None,
    mmproj_override: str | None,
) -> tuple[str, str, Path, Path]:
    models_dir = Path(cfg["TTIEN_OCR_MODELS_DIR"])
    repo_id = cfg.get("TTIEN_OCR_HF_REPO", catalog.DEFAULT_HF_REPO)
    venv_python = Path(cfg["TTIEN_OCR_VENV_PYTHON"]) if cfg.get("TTIEN_OCR_VENV_PYTHON") else None

    if quant_override is None and mmproj_override is None:
        return (
            cfg.get("TTIEN_OCR_QUANT", "Q4_K_M"),
            cfg.get("TTIEN_OCR_MMPROJ", "f16"),
            Path(cfg["TTIEN_OCR_MODEL_PATH"]),
            Path(cfg["TTIEN_OCR_MMPROJ_PATH"]),
        )

    quant = catalog.normalize_quant(quant_override or cfg.get("TTIEN_OCR_QUANT", "Q4_K_M"))
    if mmproj_override and mmproj_override.lower() != "auto":
        mmproj = catalog.normalize_mmproj(mmproj_override)
    elif quant_override:
        mmproj = catalog.QUANT_CATALOG[quant]["default_mmproj"]
    else:
        mmproj = catalog.normalize_mmproj(cfg.get("TTIEN_OCR_MMPROJ", "f16"))

    model_path, mmproj_path = setup_env.download_model_files(
        repo_id=repo_id,
        quant=quant,
        mmproj=mmproj,
        models_dir=models_dir,
        venv_python=venv_python,
    )
    return quant, mmproj, model_path, mmproj_path


def cmd_run(args: argparse.Namespace) -> int:
    cfg = catalog.load_config()
    _require_configured(cfg)

    if not args.stdout and args.output_path is None:
        raise ValueError("Provide an OUTPUT_PATH or pass --stdout.")

    input_path = Path(args.input_path).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    quant, mmproj, model_path, mmproj_path = _resolve_model_selection(
        cfg,
        quant_override=args.quant,
        mmproj_override=args.mmproj,
    )

    port = int(cfg.get("TTIEN_OCR_PORT", str(catalog.DEFAULT_PORT)))
    ctx = args.ctx if args.ctx is not None else int(cfg.get("TTIEN_OCR_CTX", str(catalog.QUANT_CATALOG[quant]["recommended_ctx"])))
    ngl = int(cfg.get("TTIEN_OCR_NGL", "99"))
    reasoning = args.reasoning or cfg.get("TTIEN_OCR_REASONING", "off")

    ensure_server_running(
        cfg=cfg,
        model_path=model_path,
        mmproj_path=mmproj_path,
        quant=quant,
        mmproj=mmproj,
        ctx=ctx,
        ngl=ngl,
        reasoning=reasoning,
        port=port,
        quiet_stdout=args.stdout,
    )

    chandra_cmd = build_chandra_command(
        chandra_bin=cfg["TTIEN_OCR_CHANDRA_BIN"],
        input_path=input_path,
        output_path=args.output_path,
        port=port,
        model_alias=cfg.get("VLLM_MODEL_NAME", catalog.DEFAULT_MODEL_ALIAS),
        api_key=cfg.get("VLLM_API_KEY", "EMPTY"),
        stdout_mode=args.stdout,
        page_range=args.page_range,
        recursive=args.recursive,
        no_images=args.no_images,
        include_headers_footers=args.include_headers_footers,
        no_html=args.no_html,
        no_chunks=args.no_chunks,
        paginate_output=args.paginate_output,
        batch_size=args.batch_size,
        max_workers=args.max_workers,
        max_output_tokens=args.max_output_tokens,
    )

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["VLLM_API_BASE"] = f"http://127.0.0.1:{port}/v1"
    env["VLLM_MODEL_NAME"] = cfg.get("VLLM_MODEL_NAME", catalog.DEFAULT_MODEL_ALIAS)
    env["VLLM_API_KEY"] = cfg.get("VLLM_API_KEY", "EMPTY")

    try:
        res = subprocess.run(chandra_cmd, env=env, check=False)
        return res.returncode
    finally:
        if args.stop_after:
            stop_llama_server(cfg, quiet_stdout=args.stdout)


def cmd_models(args: argparse.Namespace) -> int:
    cfg = catalog.load_config()
    hw = catalog.detect_hardware()
    setup_env.print_hardware_summary(hw)
    active_quant = cfg.get("TTIEN_OCR_QUANT")
    models_dir = Path(cfg["TTIEN_OCR_MODELS_DIR"]) if cfg.get("TTIEN_OCR_MODELS_DIR") else None
    setup_env.print_quant_table(
        hw,
        show_all=args.all,
        active_quant=active_quant,
        models_dir=models_dir,
    )
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    cfg = catalog.load_config()
    quant = catalog.normalize_quant(args.quant)
    mmproj_raw = args.mmproj or "auto"
    mmproj = (
        catalog.QUANT_CATALOG[quant]["default_mmproj"]
        if mmproj_raw.lower() == "auto"
        else catalog.normalize_mmproj(mmproj_raw)
    )
    repo_id = args.repo or cfg.get("TTIEN_OCR_HF_REPO", catalog.DEFAULT_HF_REPO)
    models_dir = Path(cfg.get("TTIEN_OCR_MODELS_DIR") or (Path.home() / ".ttien-ocr" / "models"))
    venv_python = Path(cfg["TTIEN_OCR_VENV_PYTHON"]) if cfg.get("TTIEN_OCR_VENV_PYTHON") else None

    print(f"Downloading {quant} (mmproj={mmproj}) from {repo_id} -> {models_dir}")
    model_path, mmproj_path = setup_env.download_model_files(
        repo_id=repo_id,
        quant=quant,
        mmproj=mmproj,
        models_dir=models_dir,
        venv_python=venv_python,
    )
    print(f"Done:\n  Model : {model_path}\n  MMProj: {mmproj_path}")

    if args.activate and cfg:
        cfg["TTIEN_OCR_HF_REPO"] = repo_id
        cfg["TTIEN_OCR_QUANT"] = quant
        cfg["TTIEN_OCR_MMPROJ"] = mmproj
        cfg["TTIEN_OCR_MODEL_PATH"] = str(model_path)
        cfg["TTIEN_OCR_MMPROJ_PATH"] = str(mmproj_path)
        cfg["TTIEN_OCR_CTX"] = str(catalog.QUANT_CATALOG[quant]["recommended_ctx"])
        saved = catalog.save_config(cfg)
        print(f"Activated {quant} in {saved}")

    return 0


def cmd_switch(args: argparse.Namespace) -> int:
    cfg = catalog.load_config()
    _require_configured(cfg)

    quant = catalog.normalize_quant(args.quant)
    mmproj_raw = args.mmproj or "auto"
    mmproj = (
        catalog.QUANT_CATALOG[quant]["default_mmproj"]
        if mmproj_raw.lower() == "auto"
        else catalog.normalize_mmproj(mmproj_raw)
    )

    repo_id = cfg.get("TTIEN_OCR_HF_REPO", catalog.DEFAULT_HF_REPO)
    models_dir = Path(cfg["TTIEN_OCR_MODELS_DIR"])
    venv_python = Path(cfg["TTIEN_OCR_VENV_PYTHON"]) if cfg.get("TTIEN_OCR_VENV_PYTHON") else None

    model_path, mmproj_path = setup_env.download_model_files(
        repo_id=repo_id,
        quant=quant,
        mmproj=mmproj,
        models_dir=models_dir,
        venv_python=venv_python,
    )

    cfg["TTIEN_OCR_QUANT"] = quant
    cfg["TTIEN_OCR_MMPROJ"] = mmproj
    cfg["TTIEN_OCR_MODEL_PATH"] = str(model_path)
    cfg["TTIEN_OCR_MMPROJ_PATH"] = str(mmproj_path)
    cfg["TTIEN_OCR_CTX"] = str(catalog.QUANT_CATALOG[quant]["recommended_ctx"])
    saved = catalog.save_config(cfg)
    print(f"Switched active model to {quant} (mmproj={mmproj}) in {saved}")

    data_dir = Path(cfg.get("TTIEN_OCR_DATA_DIR") or (Path.home() / ".ttien-ocr"))
    state = _read_state(data_dir)
    port = int(cfg.get("TTIEN_OCR_PORT", str(catalog.DEFAULT_PORT)))
    was_running = bool(state and _is_pid_running(int(state.get("pid", 0))))

    if was_running or args.restart:
        stop_llama_server(cfg)
        start_llama_server(
            cfg=cfg,
            model_path=model_path,
            mmproj_path=mmproj_path,
            quant=quant,
            mmproj=mmproj,
            ctx=int(cfg["TTIEN_OCR_CTX"]),
            ngl=int(cfg.get("TTIEN_OCR_NGL", "99")),
            reasoning=cfg.get("TTIEN_OCR_REASONING", "off"),
            port=port,
        )

    return 0


def cmd_server(args: argparse.Namespace) -> int:
    cfg = catalog.load_config()
    action = args.server_action
    port = int(cfg.get("TTIEN_OCR_PORT", str(catalog.DEFAULT_PORT)))
    data_dir = Path(cfg.get("TTIEN_OCR_DATA_DIR") or (Path.home() / ".ttien-ocr"))

    if action == "stop":
        stopped = stop_llama_server(cfg)
        if not stopped:
            print("[ttien-ocr] llama-server is not running.")
        return 0

    if action == "status":
        state = _read_state(data_dir)
        healthy = check_server_health(port, timeout=1.5)
        if state and _is_pid_running(int(state.get("pid", 0))):
            health_txt = "READY" if healthy else "STARTING/UNHEALTHY"
            print(
                f"[ttien-ocr] llama-server RUNNING ({health_txt}): "
                f"PID={state['pid']}, quant={state.get('quant')}, "
                f"mmproj={state.get('mmproj')}, endpoint=http://127.0.0.1:{port}/v1"
            )
        elif healthy:
            print(f"[ttien-ocr] External OpenAI/llama server responding on http://127.0.0.1:{port}/v1")
        else:
            print(f"[ttien-ocr] llama-server is STOPPED (configured port {port}).")
        return 0

    if action == "start":
        _require_configured(cfg)
        quant, mmproj, model_path, mmproj_path = _resolve_model_selection(
            cfg,
            quant_override=args.quant,
            mmproj_override=None,
        )
        ctx = args.ctx if args.ctx is not None else int(cfg.get("TTIEN_OCR_CTX", str(catalog.QUANT_CATALOG[quant]["recommended_ctx"])))
        ngl = int(cfg.get("TTIEN_OCR_NGL", "99"))
        reasoning = args.reasoning or cfg.get("TTIEN_OCR_REASONING", "off")
        ensure_server_running(
            cfg=cfg,
            model_path=model_path,
            mmproj_path=mmproj_path,
            quant=quant,
            mmproj=mmproj,
            ctx=ctx,
            ngl=ngl,
            reasoning=reasoning,
            port=port,
        )
        return 0

    raise ValueError(f"Unknown server action: {action}")


def cmd_doctor(_args: argparse.Namespace) -> int:
    cfg_path = catalog.get_config_path()
    cfg = catalog.load_config(cfg_path)
    hw = catalog.detect_hardware()
    setup_env.print_hardware_summary(hw)

    checks = [
        ("Config file", cfg_path, cfg_path.is_file()),
        ("chandra CLI", Path(cfg.get("TTIEN_OCR_CHANDRA_BIN", "")), bool(cfg.get("TTIEN_OCR_CHANDRA_BIN")) and Path(cfg["TTIEN_OCR_CHANDRA_BIN"]).is_file()),
        ("llama-server", Path(cfg.get("TTIEN_OCR_LLAMA_SERVER", "")), bool(cfg.get("TTIEN_OCR_LLAMA_SERVER")) and Path(cfg["TTIEN_OCR_LLAMA_SERVER"]).is_file()),
        ("Active GGUF", Path(cfg.get("TTIEN_OCR_MODEL_PATH", "")), bool(cfg.get("TTIEN_OCR_MODEL_PATH")) and Path(cfg["TTIEN_OCR_MODEL_PATH"]).is_file()),
        ("Active MMProj", Path(cfg.get("TTIEN_OCR_MMPROJ_PATH", "")), bool(cfg.get("TTIEN_OCR_MMPROJ_PATH")) and Path(cfg["TTIEN_OCR_MMPROJ_PATH"]).is_file()),
    ]

    print("\n== Environment Check ==")
    all_ok = True
    for label, path_val, ok in checks:
        mark = "OK" if ok else "MISSING"
        if not ok:
            all_ok = False
        print(f"  [{mark:<7}] {label:<14}: {path_val if str(path_val) else '<unset>'}")

    port = int(cfg.get("TTIEN_OCR_PORT", str(catalog.DEFAULT_PORT)))
    healthy = check_server_health(port, timeout=1.5)
    print(f"  [{'READY' if healthy else 'STOPPED':<7}] {'Server':<14}: http://127.0.0.1:{port}/v1 (auto-starts on `run`)")

    if not all_ok:
        setup_script = SCRIPT_DIR / "setup_env.py"
        print(f"\nFix missing components by running:\n  python \"{setup_script}\"")
        return 1

    print(
        f"\nActive quantization: {cfg.get('TTIEN_OCR_QUANT')} "
        f"(mmproj={cfg.get('TTIEN_OCR_MMPROJ')}, ctx={cfg.get('TTIEN_OCR_CTX')}, ngl={cfg.get('TTIEN_OCR_NGL')})"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ocr.py",
        description="ttien-ocr-skill CLI: local Chandra OCR 2 with HuggingFace GGUF quantizations.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser("run", help="Run OCR on a PDF, image, or directory.")
    p_run.add_argument("input_path", help="Input PDF, image file, or directory.")
    p_run.add_argument("output_path", nargs="?", default=None, help="Output directory (omit if using --stdout).")
    p_run.add_argument("--stdout", action="store_true", help="Write Markdown directly to stdout.")
    p_run.add_argument("--page-range", type=str, default=None, help="1-indexed PDF pages (e.g. '1-5,7').")
    p_run.add_argument("-r", "--recursive", action="store_true", help="Recursively scan directory inputs.")
    p_run.add_argument("--no-images", action="store_true", help="Do not save cropped images.")
    p_run.add_argument("--include-headers-footers", action="store_true", help="Include page headers and footers.")
    p_run.add_argument("--no-html", action="store_true", help="Do not save .html output.")
    p_run.add_argument("--no-chunks", action="store_true", help="Do not save _chunks.json output.")
    p_run.add_argument("--paginate-output", action="store_true", help="Insert page separators between pages.")
    p_run.add_argument("--batch-size", type=int, default=None, help="Batch size for Chandra CLI.")
    p_run.add_argument("--max-workers", type=int, default=None, help="Parallel workers for vLLM/llama-server.")
    p_run.add_argument("--max-output-tokens", type=int, default=None, help="Max output tokens per page.")
    p_run.add_argument("--quant", type=str, default=None, help="Temporarily use/download another quantization.")
    p_run.add_argument("--mmproj", type=str, default=None, help="Override mmproj precision (f16, bf16, q8_0).")
    p_run.add_argument("--reasoning", choices=["on", "off"], default=None, help="Override --reasoning mode.")
    p_run.add_argument("--ctx", type=int, default=None, help="Override llama-server context length.")
    server_grp = p_run.add_mutually_exclusive_group()
    server_grp.add_argument("--stop-after", action="store_true", help="Stop llama-server after OCR completes.")
    server_grp.add_argument("--keep-server", action="store_true", help="Keep llama-server running (default).")

    # models
    p_models = sub.add_parser("models", help="Show detected hardware and GGUF quantizations.")
    p_models.add_argument("--all", action="store_true", help="Show all 14 quantizations (default shows featured 8).")

    # download
    p_dl = sub.add_parser("download", help="Download a GGUF quantization from HuggingFace.")
    p_dl.add_argument("quant", help="Quantization name (e.g. Q4_K_M, Q5_K_M, Q8_0).")
    p_dl.add_argument("--mmproj", default="auto", help="Projector precision: auto, f16, bf16, q8_0.")
    p_dl.add_argument("--repo", default=None, help="Override HuggingFace repo.")
    p_dl.add_argument("--activate", action="store_true", help="Set as active default model after downloading.")

    # switch
    p_sw = sub.add_parser("switch", help="Download (if needed) and switch active quantization.")
    p_sw.add_argument("quant", help="Target quantization (e.g. Q3_K_M, Q4_K_M, Q5_K_M, Q8_0).")
    p_sw.add_argument("--mmproj", default="auto", help="Projector precision: auto, f16, bf16, q8_0.")
    p_sw.add_argument("--restart", action="store_true", help="Start or restart llama-server immediately.")

    # server
    p_srv = sub.add_parser("server", help="Manage background llama-server lifecycle.")
    p_srv.add_argument("server_action", choices=["start", "stop", "status"])
    p_srv.add_argument("--quant", default=None, help="Quantization override for `server start`.")
    p_srv.add_argument("--ctx", type=int, default=None, help="Context size override for `server start`.")
    p_srv.add_argument("--reasoning", choices=["on", "off"], default=None, help="Reasoning flag for `server start`.")

    # doctor
    sub.add_parser("doctor", help="Check installation, active model files, and server health.")

    return parser


def preprocess_argv(argv: list[str]) -> list[str]:
    """Allow shortcut `ocr.py <existing_file_or_dir> ...` as `ocr.py run <existing_file_or_dir> ...`."""
    if not argv:
        return argv
    first = argv[0]
    if first in SUBCOMMANDS or first.startswith("-"):
        return argv
    if Path(first).expanduser().exists():
        return ["run", *argv]
    return argv


def main(argv: list[str] | None = None) -> int:
    setup_env.configure_utf8_stdio()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parsed = build_parser().parse_args(preprocess_argv(raw_argv))

    try:
        if parsed.command == "run":
            return cmd_run(parsed)
        if parsed.command == "models":
            return cmd_models(parsed)
        if parsed.command == "download":
            return cmd_download(parsed)
        if parsed.command == "switch":
            return cmd_switch(parsed)
        if parsed.command == "server":
            return cmd_server(parsed)
        if parsed.command == "doctor":
            return cmd_doctor(parsed)
    except Exception as exc:
        print(f"[ttien-ocr] Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
