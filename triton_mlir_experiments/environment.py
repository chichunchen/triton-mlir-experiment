from __future__ import annotations

import os
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
ENV_FILE = REPO_ROOT / ".triton-experiments.env"
DEFAULT_VENDOR_TRITON = REPO_ROOT / ".vendor" / "triton"


def _read_env_file() -> dict[str, str]:
    if not ENV_FILE.exists():
        return {}
    env: dict[str, str] = {}
    for raw_line in ENV_FILE.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip("'").strip('"')
    return env


def resolve_triton_source_dir() -> Path:
    env_file = _read_env_file()
    parent_checkout = REPO_ROOT.parent
    candidates = [
        os.environ.get("TRITON_SOURCE_DIR"),
        env_file.get("TRITON_SOURCE_DIR"),
        str(parent_checkout)
        if (parent_checkout / "python" / "requirements.txt").exists()
        and (parent_checkout / "third_party" / "nvidia" / "backend" / "compiler.py").exists()
        else None,
        str(DEFAULT_VENDOR_TRITON) if DEFAULT_VENDOR_TRITON.exists() else None,
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser().resolve()
        if (path / "python" / "requirements.txt").exists() and (path / "third_party" / "nvidia" / "backend" /
                                                                 "compiler.py").exists():
            return path
    raise RuntimeError(
        "unable to find a Triton source checkout; run ./setup.sh or set TRITON_SOURCE_DIR explicitly")


def ensure_triton_source_on_path() -> Path:
    triton_source_dir = resolve_triton_source_dir()
    if str(triton_source_dir) not in sys.path:
        sys.path.insert(0, str(triton_source_dir))
    return triton_source_dir


def default_artifacts_dir() -> Path:
    return REPO_ROOT / "artifacts"

