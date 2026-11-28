# High-level and low-level design

## High-level design

Prediction requests → validation → versioned LRU → bounded priority queue → dynamic batch builder → model.predict in worker thread → futures + metrics

## Low-level design

Engine validates each finite 1D input and resolves a model version. A stable priority queue orders requests by integer priority and arrival. A worker forms batches within a time budget, groups by version and input shape, and dispatches model.predict through asyncio.to_thread. Futures return results to callers. Cache keys combine model version, shape and input digest. Capacity limits outstanding uncached requests.

## Complexity and trade-offs

Priority queue insertion/removal O(log Q); cache lookup amortized O(1), plus O(d) hashing; forming a batch costs O(Bd) for copying B inputs of d features plus model inference. Pending requests use O(Qd) and cached scalar predictions O(C).

## Failure modes and scope

Local CPU scikit-learn model, not a deployed HTTP service, GPU runtime, ONNX or quantized model. One batching worker; high-priority arrivals cannot preempt an active batch and can starve low-priority work. Version routing is static; no hot swapping. Burst benchmark is not a production load test; tracemalloc excludes native allocations. Model accuracy is measured on a held-out subset of the built-in digits dataset.

## Reproducing tests and benchmarks

Run `python -m pytest -q` and `python benchmark.py`. See `reports/` for local output. Memory measurements are Python allocation peaks, not whole-process RSS.
