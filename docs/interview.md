# Interview preparation

## Project introduction (adapt after studying the code)

This project explores async priority inference queue, dynamic batches, model version routing and lru caching. Engine validates each finite 1D input and resolves a model version. A stable priority queue orders requests by integer priority and arrival. A worker forms batches within a time budget, groups by version and input shape, and dispatches model.predict through asyncio.to_thread. Futures return results to callers. Cache keys combine model version, shape and input digest. Capacity limits outstanding uncached requests. The benchmark compares local configurations under a documented workload. I would not generalize those results to production traffic.

## Questions and answers

**Why dynamic batching?**

One vectorized model call can replace many individual calls, trading waiting time for throughput.

**What is backpressure?**

Reject new uncached work when pending capacity is reached.

**Why version the cache?**

The same input can have different predictions from different models.

**What is p95 latency?**

95% of measured requests completed within that time.

**Why use to_thread?**

Avoid blocking the event loop during synchronous model prediction.

## Learn and explain

Priority queue insertion/removal O(log Q); cache lookup amortized O(1), plus O(d) hashing; forming a batch costs O(Bd) for copying B inputs of d features plus model inference. Pending requests use O(Qd) and cached scalar predictions O(C).

Local CPU scikit-learn model, not a deployed HTTP service, GPU runtime, ONNX or quantized model. One batching worker; high-priority arrivals cannot preempt an active batch and can starve low-priority work. Version routing is static; no hot swapping. Burst benchmark is not a production load test; tracemalloc excludes native allocations. Model accuracy is measured on a held-out subset of the built-in digits dataset.
