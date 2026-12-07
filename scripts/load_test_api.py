"""Measure latency and throughput against a locally running API instance."""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

BASE_URL = os.getenv("AUTHENTICITY_API_URL", "http://127.0.0.1:8000")
REQUESTS = int(os.getenv("LOAD_TEST_REQUESTS", "24"))
CONCURRENCY = int(os.getenv("LOAD_TEST_CONCURRENCY", "4"))
PAYLOADS = (
    {"url": "https://secure-bank-check.example.com/login"},
    {"url": "https://www.wikipedia.org/"},
    {"url": "http://192.0.2.10/verify-account"},
)


async def main() -> dict[str, Any]:
    """Run bounded concurrent URL endpoint requests and save observed timings."""
    semaphore = asyncio.Semaphore(CONCURRENCY)
    timings: list[float] = []
    statuses: list[int] = []

    async with httpx.AsyncClient(base_url=BASE_URL, timeout=60) as client:
        for payload in PAYLOADS[:2]:
            response = await client.post("/api/v1/analyze/url", json=payload)
            response.raise_for_status()

        async def send(index: int) -> None:
            async with semaphore:
                start = time.perf_counter()
                response = await client.post(
                    "/api/v1/analyze/url", json=PAYLOADS[index % len(PAYLOADS)]
                )
                timings.append((time.perf_counter() - start) * 1000)
                statuses.append(response.status_code)

        started = time.perf_counter()
        await asyncio.gather(*(send(index) for index in range(REQUESTS)))
        elapsed = time.perf_counter() - started

    successful = sum(status == 200 for status in statuses)
    summary = {
        "base_url": BASE_URL,
        "endpoint": "POST /api/v1/analyze/url",
        "request_count": REQUESTS,
        "concurrency": CONCURRENCY,
        "successful_requests": successful,
        "failed_requests": REQUESTS - successful,
        "elapsed_seconds": elapsed,
        "throughput_requests_per_second": successful / elapsed if elapsed else 0.0,
        "latency_ms": {
            "mean": statistics.fmean(timings) if timings else 0.0,
            "median": statistics.median(timings) if timings else 0.0,
            "p95": sorted(timings)[min(len(timings) - 1, int(0.95 * len(timings)))]
            if timings
            else 0.0,
        },
        "observed_status_counts": {
            str(status): statuses.count(status) for status in sorted(set(statuses))
        },
        "note": "Local single-process API run; excludes network latency outside loopback and does not represent a production multi-worker deployment.",
    }
    target = Path(__file__).resolve().parents[1] / "results/metrics/performance.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main()), indent=2))
