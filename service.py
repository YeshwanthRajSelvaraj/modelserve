"""A bounded, single-worker dynamic batcher and its FastAPI adapter."""
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class Input(BaseModel):
    segments: Annotated[list[Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]],
                        Field(min_length=7, max_length=7)]


def load_model():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(Path(__file__).with_name("digits.onnx")),
                                   options, providers=["CPUExecutionProvider"])

    def predict(rows):
        scores, = session.run(None, {"segments": np.asarray(rows, dtype=np.float32)})
        return scores.argmax(axis=1).tolist()

    return predict


class Batcher:
    def __init__(self, predict, size=16, delay_ms=3, capacity=128):
        if size < 1 or capacity < 1 or delay_ms < 0:
            raise ValueError("invalid batch configuration")
        self.predict = predict
        self.size = size
        self.delay = delay_ms / 1000
        self.queue = asyncio.Queue(capacity)
        self.closed = False
        self.batches = 0
        self.items = 0

    async def submit(self, row):
        if self.closed:
            raise RuntimeError("closed")
        loop = asyncio.get_running_loop()
        result = loop.create_future()
        self.queue.put_nowait((row, result, loop.time()))
        return await result

    async def close(self):
        self.closed = True
        await self.queue.put(None)

    async def run(self):
        loop = asyncio.get_running_loop()
        while True:
            first = await self.queue.get()
            if first is None:
                return
            group = [first]
            deadline = first[2] + self.delay
            stopping = False
            while len(group) < self.size:
                try:
                    if self.queue.empty():
                        if loop.time() >= deadline:
                            break
                        async with asyncio.timeout_at(deadline):
                            item = await self.queue.get()
                    else:
                        item = self.queue.get_nowait()
                except TimeoutError:
                    break
                if item is None:
                    stopping = True
                    break
                group.append(item)
            active = [(row, future) for row, future, _ in group if not future.done()]
            if active:
                try:
                    values = await asyncio.to_thread(self.predict, [row for row, _ in active])
                    if len(values) != len(active):
                        raise ValueError("model returned unexpected row count")
                except Exception as exc:
                    for _, future in active:
                        if not future.done():
                            # Never share worker frames or exception state across callers.
                            future.set_exception(RuntimeError(f"inference failed: {exc}"))
                else:
                    self.batches += 1
                    self.items += len(active)
                    for (_, future), value in zip(active, values):
                        if not future.done():
                            future.set_result((value, len(active)))
            if stopping:
                return


def create_app(size=16, delay_ms=3, capacity=128):
    @asynccontextmanager
    async def lifespan(app):
        batcher = Batcher(load_model(), size, delay_ms, capacity)
        app.state.batcher = batcher
        worker = asyncio.create_task(batcher.run())
        try:
            yield
        finally:
            await batcher.close()
            await worker

    api = FastAPI(title="ModelServe", lifespan=lifespan)

    @api.post("/predict")
    async def predict(payload: Input):
        try:
            digit, batch = await api.state.batcher.submit(payload.segments)
        except asyncio.QueueFull:
            raise HTTPException(503, "Queue full", headers={"Retry-After": "1"})
        return {"digit": digit, "batch_size": batch}

    @api.get("/stats")
    async def stats():
        b = api.state.batcher
        return {"batches": b.batches, "items": b.items, "waiting": b.queue.qsize()}

    return api


app = create_app()
