# ModelServe

**[Explore the batching lab](https://yeshwanthrajselvaraj.github.io/modelserve/)** | [FastAPI service](service.py) | [Tests](test_service.py) | [All nine measurements](docs/results.json)

A bounded, asynchronous inference service for ONNX Runtime. A small seven-segment display recognizer makes it easy to trace how inputs become a batch, how outputs get back to the correct callers and when batching hurts latency.

**Key finding:** With waves of eight requests, a batch limit of four processed 961.6 requests/s versus 504.0 at a limit of one. With a single outstanding request, waiting for a batch cut throughput from 665.9 to 63.1 requests/s. The arrival pattern matters.

## Preview from a fresh clone

Use Git and Python 3.8+ for this local preview. Substitute `python3` or `py` if needed.

```sh
git clone https://github.com/YeshwanthRajSelvaraj/modelserve.git
cd modelserve
python -m http.server 8792 --bind 127.0.0.1 --directory docs
```

Open [localhost:8792](http://127.0.0.1:8792/). Change the request wave and batch limit to compare runs from `results.json`. Select a digit, then toggle a segment. This browser demo reads `templates.json` without starting the API. To send real HTTP requests, follow **Run locally** below. Stop the preview with Ctrl+C.

## Architecture

```mermaid
flowchart LR
    U[HTTP client] --> V[FastAPI validation]
    V --> Q{Queue has space?}
    Q -->|No| O[503 Retry-After]
    Q -->|Yes| B[Bounded asyncio queue]
    B --> W[One batching worker]
    W --> T[ONNX Runtime CPU thread]
    T --> F[Resolve individual futures]
    F --> U
```

Each request carries an enqueue timestamp and a future. The worker drains available requests up to its limit, then waits for more only until the oldest request's collection deadline. The default queue holds 128 waiting requests. The batch limit is 16 and the collection target is 3 ms. OS scheduling and time already spent queued can make actual latency much higher.

```mermaid
sequenceDiagram
    participant A as Caller A
    participant B as Caller B
    participant W as Worker
    participant M as ONNX Runtime
    A->>W: Enqueue row and future A
    B->>W: Enqueue row and future B
    W->>M: One matrix with two rows
    M-->>W: Two predictions
    W-->>A: Resolve future A with row 0
    W-->>B: Resolve future B with row 1
```

Cancelled requests are skipped before inference when possible. A model exception fails active callers individually and the worker continues. Shutdown stops admission and flushes pending work. Each server process owns its own queue.

## Run locally

Python 3.12, with commands below for a POSIX shell. On Windows activate the environment with `.venv\Scripts\Activate.ps1`.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python build_model.py
python -m unittest -v
python -m uvicorn service:app --host 127.0.0.1 --port 8000
```

Open [the API docs](http://127.0.0.1:8000/docs) or submit a digit from another terminal.

```sh
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"segments":[0,1,1,0,0,0,0]}'
curl http://127.0.0.1:8000/stats
```

The example predicts digit 1. Input order is top, upper right, lower right, bottom, lower left, upper left and middle. Each intensity must be in [0,1]. Invalid shapes or values produce HTTP 422. A saturated waiting queue returns HTTP 503 and a one-second retry hint.

## Model and correctness

[The model builder](build_model.py) converts ten binary templates into a dynamic-batch ONNX Gemm graph. Maximizing `2 x.t - ||t||^2` over templates gives the nearest template by squared Euclidean distance. [The tests](test_service.py) compare 100 seeded continuous inputs against a NumPy oracle and check all ten clean digits through HTTP, malformed requests, cancellation, overload, timeout flushing, inference failure recovery and shutdown.

The browser runs the same distance rule in JavaScript using exported templates and displays recorded API measurements. It does not call a hosted inference backend. The model demonstrates serving mechanics with known outputs, without training on personal data.

## Benchmark

Run `python benchmark.py` to regenerate [results.json](docs/results.json). For each configuration the script warms up with 32 requests, then times 512 requests in fixed waves. Each wave waits for all responses before the next begins. Throughput includes wave setup. Per-request latency covers the HTTPX request through the in-process ASGI response.

| Requests per wave | Batch limit | Model calls | Requests/s | p50 ms | p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 512 | 665.9 | 1.253 | 2.617 |
| 1 | 4 | 512 | 63.1 | 15.781 | 19.810 |
| 1 | 16 | 512 | 63.3 | 15.702 | 20.119 |
| 8 | 1 | 512 | 504.0 | 8.913 | 13.705 |
| 8 | 4 | 128 | 961.6 | 4.801 | 7.514 |
| 8 | 16 | 64 | 485.7 | 12.247 | 23.233 |
| 32 | 1 | 512 | 602.1 | 28.020 | 39.116 |
| 32 | 4 | 128 | 646.2 | 23.601 | 43.971 |
| 32 | 16 | 32 | 576.5 | 21.730 | 125.605 |

One local run per configuration on Windows, Intel Core i5-1135G7, Python 3.12, ONNX Runtime 1.22.1 with one intra-op and one inter-op thread. Includes validation, queueing, thread handoff, inference and serialization. Excludes TCP, a reverse proxy and GPU execution. At 32 concurrent requests, the largest batch cut model calls to 32 but had the worst tail latency. Rerun under representative load before tuning a deployment.

---

If you find this project useful, please consider giving it a ⭐ star!
