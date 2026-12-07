"""Measure live endpoint latency, process memory and local concurrent load."""

from __future__ import annotations

import asyncio
import io
import json
import platform
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import httpx
import matplotlib.pyplot as plt
import psutil
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "http://127.0.0.1:8000"
ROUNDS = 5


def png_fixture(text: str = "Synthetic message sample") -> bytes:
    """Return a small synthetic screenshot/image fixture in memory."""
    image = Image.new("RGB", (720, 420), "#FFFFFF")
    draw = ImageDraw.Draw(image)
    draw.rectangle((12, 12, 708, 408), outline="#0A0A0A", width=3)
    draw.text((32, 45), text, fill="#0A0A0A")
    draw.text((32, 90), "https://secure-login.example.test/verify", fill="#B8330A")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def server_memory_mb() -> float | None:
    """Sum RSS for the local Uvicorn process tree, if process inspection works."""
    roots: list[psutil.Process] = []
    for process in psutil.process_iter(["cmdline"]):
        try:
            command = " ".join(process.info.get("cmdline") or []).casefold()
            if "uvicorn" in command and "backend.app.main" in command:
                roots.append(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if not roots:
        return None
    observed: dict[int, psutil.Process] = {}
    for root in roots:
        observed[root.pid] = root
        try:
            observed.update({child.pid: child for child in root.children(recursive=True)})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    total = 0
    for process in observed.values():
        try:
            total += process.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return round(total / (1024 * 1024), 2)


def percentile(values: list[float], q: float) -> float:
    """Return a linearly interpolated percentile for measured observations."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


async def measure_endpoints(client: httpx.AsyncClient) -> dict[str, Any]:
    """Measure p50/p95 for each routed API operation using valid local payloads."""
    image = png_fixture()
    jobs: dict[str, Callable[[], Any]] = {
        "GET /api/v1/health": lambda: client.get("/api/v1/health"),
        "GET /api/v1/models": lambda: client.get("/api/v1/models"),
        "POST /api/v1/analyze/text": lambda: client.post("/api/v1/analyze/text", json={"text": "Your account is verified; no response is required."}),
        "POST /api/v1/analyze/email": lambda: client.post("/api/v1/analyze/email", json={"text": "From: help@example.test\nSubject: Project update\n\nPlease review the agenda at https://www.wikipedia.org/"}),
        "POST /api/v1/analyze/url": lambda: client.post("/api/v1/analyze/url", json={"url": "https://www.wikipedia.org/"}),
        "POST /api/v1/analyze/image": lambda: client.post("/api/v1/analyze/image", files={"file": ("fixture.png", image, "image/png")}),
        "POST /api/v1/analyze/screenshot": lambda: client.post("/api/v1/analyze/screenshot", files={"file": ("fixture.png", image, "image/png")}),
        "POST /api/v1/analyze/combined": lambda: client.post("/api/v1/analyze/combined", data={"text": "Routine project update. No action required.", "url": "https://www.wikipedia.org/"}, files={"image": ("fixture.png", image, "image/png"), "screenshot": ("screen.png", image, "image/png")}),
        "POST /api/v1/report/pdf": lambda: client.post("/api/v1/report/pdf", json={"result": {"analysis": {}, "risk_assessment": {"overall_score": 10, "level": "Very Low", "recommendations": ["Verify independently."]}}}),
    }
    measured: dict[str, Any] = {}
    for name, request in jobs.items():
        durations: list[float] = []
        statuses: list[int] = []
        for _ in range(ROUNDS):
            started = time.perf_counter()
            response = await request()
            durations.append((time.perf_counter() - started) * 1000)
            statuses.append(response.status_code)
        measured[name] = {
            "sample_count": len(durations),
            "http_status_counts": {str(code): statuses.count(code) for code in sorted(set(statuses))},
            "p50_ms": round(percentile(durations, 0.50), 2),
            "p95_ms": round(percentile(durations, 0.95), 2),
            "mean_ms": round(statistics.fmean(durations), 2),
            "all_successful": all(code == 200 for code in statuses),
        }
    return measured


async def measure_concurrency(client: httpx.AsyncClient, users: int, requests_per_user: int) -> dict[str, Any]:
    """Send a bounded URL request burst with the requested simultaneous clients."""
    semaphore = asyncio.Semaphore(users)
    durations: list[float] = []
    statuses: list[int] = []

    async def send(index: int) -> None:
        async with semaphore:
            start = time.perf_counter()
            response = await client.post("/api/v1/analyze/url", json={"url": f"https://www.wikipedia.org/wiki/item-{index}"})
            durations.append((time.perf_counter() - start) * 1000)
            statuses.append(response.status_code)

    request_count = users * requests_per_user
    started = time.perf_counter()
    await asyncio.gather(*(send(index) for index in range(request_count)))
    elapsed = time.perf_counter() - started
    successful = sum(status == 200 for status in statuses)
    return {
        "simultaneous_users": users,
        "request_count": request_count,
        "successful_requests": successful,
        "failed_requests": request_count - successful,
        "elapsed_seconds": round(elapsed, 4),
        "throughput_requests_per_second": round(successful / elapsed, 2) if elapsed else 0.0,
        "p50_ms": round(percentile(durations, 0.50), 2),
        "p95_ms": round(percentile(durations, 0.95), 2),
        "status_counts": {str(code): statuses.count(code) for code in sorted(set(statuses))},
    }


async def main() -> dict[str, Any]:
    """Save reproducible endpoint and concurrency observations."""
    rss_before = server_memory_mb()
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=180, limits=httpx.Limits(max_connections=60)) as client:
        health = await client.get("/api/v1/health")
        health.raise_for_status()
        endpoints = await measure_endpoints(client)
        concurrency = {
            "10": await measure_concurrency(client, users=10, requests_per_user=2),
            "50": await measure_concurrency(client, users=50, requests_per_user=1),
        }
    rss_after = server_memory_mb()
    try:
        import torch

        gpu_available = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if gpu_available else None
    except ImportError:
        gpu_available, gpu_name = False, None
    summary = {
        "base_url": BASE_URL,
        "test_environment": {"platform": platform.platform(), "logical_cpu_count": psutil.cpu_count(logical=True), "physical_cpu_count": psutil.cpu_count(logical=False), "gpu_available": gpu_available, "gpu_name": gpu_name},
        "server_memory_mb": {"before_measurements": rss_before, "after_measurements": rss_after, "measurement": "RSS summed over matching local Uvicorn process tree via psutil."},
        "endpoints": endpoints,
        "concurrency": concurrency,
        "notes": ["Loopback measurements on one local API service; not a remote or multi-worker benchmark.", "Concurrency workload uses the URL endpoint. Endpoint latencies use five requests per route.", "GPU comparison is unavailable when no CUDA device is detected; CPU is the observed inference path."],
    }
    metrics_path = ROOT / "results/metrics/performance.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    names = list(endpoints)
    p50 = [endpoints[name]["p50_ms"] for name in names]
    p95 = [endpoints[name]["p95_ms"] for name in names]
    fig, ax = plt.subplots(figsize=(12, 6))
    positions = list(range(len(names)))
    ax.barh([value - 0.18 for value in positions], p50, height=0.34, color="#E8420F", label="p50")
    ax.barh([value + 0.18 for value in positions], p95, height=0.34, color="#0A0A0A", label="p95")
    ax.set_yticks(positions, [name.replace("/api/v1/", "") for name in names], fontsize=8)
    ax.set_xlabel("Loopback response time (ms)")
    ax.set_title("Local API endpoint response times")
    ax.legend(frameon=False)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    figure_dir = ROOT / "results/figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / "api_endpoint_latency.png", dpi=180)
    plt.close(fig)

    loads = [concurrency[str(users)] for users in (10, 50)]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["10 users", "50 users"], [row["throughput_requests_per_second"] for row in loads], color=["#E8420F", "#0A0A0A"])
    ax.set_ylabel("Successful requests per second")
    ax.set_title("Local URL endpoint concurrency")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(figure_dir / "api_concurrency.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    asyncio.run(main())
