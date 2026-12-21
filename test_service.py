import asyncio
import unittest

import httpx
import numpy as np

from build_model import CODES
from service import Batcher, create_app, load_model


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    def test_onnx_against_distance_oracle(self):
        templates = np.array([list(map(int, code)) for code in CODES])
        rows = np.random.default_rng(42).random((100, 7))
        exact = ((rows[:, None, :] - templates) ** 2).sum(axis=2).argmin(axis=1)
        self.assertEqual(load_model()(rows), exact.tolist())

    async def test_http(self):
        app = create_app(size=4, delay_ms=25)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://test") as client:
                for row in [[0], [-1] * 7, [1.1] * 7]:
                    res = await client.post("/predict", json={"segments": row})
                    self.assertEqual(res.status_code, 422)
                responses = await asyncio.gather(*(client.post("/predict",
                    json={"segments": list(map(int, code))}) for code in CODES))
                self.assertEqual([r.json()["digit"] for r in responses], list(range(10)))
                self.assertTrue(all(r.json()["batch_size"] <= 4 for r in responses))
                self.assertEqual((await client.get("/stats")).json()["items"], 10)

    async def test_backpressure_and_cancellation(self):
        b = Batcher(lambda rows: rows, capacity=1)
        first = asyncio.create_task(b.submit(3))
        await asyncio.sleep(0)
        with self.assertRaises(asyncio.QueueFull):
            await b.submit(4)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        worker = asyncio.create_task(b.run())
        await b.close()
        await worker
        self.assertEqual(b.items, 0)

    async def test_partial_timeout(self):
        b = Batcher(lambda rows: rows, size=3, delay_ms=2)
        worker = asyncio.create_task(b.run())
        self.assertEqual(await asyncio.wait_for(b.submit(3), 2), (3, 1))
        await b.close()
        await worker

    async def test_failure_recovery(self):
        b = Batcher(lambda rows: [], size=1)
        worker = asyncio.create_task(b.run())
        with self.assertRaisesRegex(RuntimeError, "row count"):
            await b.submit(5)
        b.predict = lambda rows: rows
        self.assertEqual(await asyncio.wait_for(b.submit(9), 3), (9, 1))
        await b.close()
        await worker

    async def test_shutdown_flushes_pending(self):
        b = Batcher(lambda rows: rows, size=5, delay_ms=5000)
        jobs = [asyncio.create_task(b.submit(i)) for i in range(3)]
        await asyncio.sleep(0)
        await b.close()
        await b.run()
        self.assertEqual(await asyncio.gather(*jobs), [(0, 3), (1, 3), (2, 3)])


if __name__ == "__main__":
    unittest.main()
