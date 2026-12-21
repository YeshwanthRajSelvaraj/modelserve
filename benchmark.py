"""In-process ASGI benchmark. Use a fixed outstanding request count per wave."""
import asyncio
import json
import time
from pathlib import Path

import httpx
import numpy as np

from build_model import CODES
from service import create_app


async def measure(size, concurrency, total=512):
    app = create_app(size=size, delay_ms=3)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://lab") as client:
            async def one(i):
                data = {"segments": list(map(int, CODES[i % 10]))}
                start = time.perf_counter_ns()
                response = await client.post("/predict", json=data)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                response.raise_for_status()
                assert response.json()["digit"] == i % 10
                return elapsed

            await asyncio.gather(*(one(i) for i in range(32)))
            before = app.state.batcher.batches
            start = time.perf_counter()
            latencies = []
            for wave in range(0, total, concurrency):
                latencies.extend(await asyncio.gather(*(one(wave + i) for i in range(concurrency))))
            seconds = time.perf_counter() - start
            batches = app.state.batcher.batches - before
            return dict(limit=size, concurrency=concurrency, requests=total, calls=batches,
                        rps=round(total/seconds, 1), p50=round(float(np.median(latencies)), 3),
                        p95=round(float(np.percentile(latencies, 95)), 3))


async def main():
    rows = []
    for c in [1, 8, 32]:
        for size in [1, 4, 16]:
            row = await measure(size, c)
            rows.append(row)
            print(row, flush=True)
    Path("docs/results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
