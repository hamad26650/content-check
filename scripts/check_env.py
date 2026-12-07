"""Collect actual host capabilities and save a machine-readable environment report."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import socket
import ssl
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULT_PATH = ROOT / "results" / "metrics" / "environment.json"


def check_internet() -> dict[str, Any]:
    """Test HTTPS reachability with a bounded request."""
    request = urllib.request.Request("https://pypi.org", method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=4) as response:
            return {"available": True, "status": response.status, "host": "pypi.org"}
    except (OSError, TimeoutError, ssl.SSLError, socket.timeout) as exc:
        return {"available": False, "error": type(exc).__name__, "host": "pypi.org"}


def gpu_status() -> dict[str, Any]:
    """Detect CUDA through optional PyTorch or NVIDIA's command-line utility."""
    if importlib.util.find_spec("torch"):
        import torch

        return {
            "available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "detected_by": "torch",
        }
    executable = shutil.which("nvidia-smi")
    return {"available": executable is not None, "cuda_version": None, "device": None, "detected_by": "nvidia-smi" if executable else "none"}


def collect() -> dict[str, Any]:
    """Return environment facts and capability checks."""
    disk = shutil.disk_usage(ROOT)
    with tempfile.NamedTemporaryFile() as temp_file:
        temp_file.write(b"ocr fallback probe")
        temp_file.flush()
        temp_file_path = Path(temp_file.name)
    temp_file_path.unlink(missing_ok=True)
    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": {"version": sys.version, "executable": sys.executable, "supported": sys.version_info >= (3, 11)},
        "gpu_cuda": gpu_status(),
        "disk_bytes": {"total": disk.total, "used": disk.used, "free": disk.free},
        "internet": check_internet(),
        "kaggle_credentials": {
            "available": bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
            or (Path.home() / ".kaggle" / "kaggle.json").is_file()
        },
        "tesseract": {"available": shutil.which("tesseract") is not None, "executable": shutil.which("tesseract")},
        "ocr_fallback": {
            "available": importlib.util.find_spec("rapidocr_onnxruntime") is not None,
            "method": "RapidOCR with ONNX Runtime CPU inference" if importlib.util.find_spec("rapidocr_onnxruntime") else None,
        },
    }


def main() -> None:
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = collect()
    RESULT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved environment report: {RESULT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
