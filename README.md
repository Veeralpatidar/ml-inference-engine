# ML Inference and Dynamic Batching Engine

Async priority inference queue, dynamic batches, model version routing and LRU caching.

## Architecture

```text
Prediction requests → validation → versioned LRU → bounded priority queue → dynamic batch builder → model.predict in worker thread → futures + metrics
```

## Run locally (Python 3.11–3.13 recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python cli.py --requests 32
python benchmark.py
```

The [scikit-learn digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) ships with scikit-learn, so no dataset download is needed.

## Design and results

- [High- and low-level design](docs/design.md)
- [Interview walkthrough](docs/interview.md)
- [Local benchmark output](reports/benchmark.json)
- [Unit test output](reports/tests.txt)
- [Benchmark environment](reports/environment.json)

Benchmark scope: scikit-learn digits real dataset; CPU local burst, 3 trials each; cache disabled; Python allocations only; excludes training.

## Limitations

Local CPU scikit-learn model, not a deployed HTTP service, GPU runtime, ONNX or quantized model. One batching worker; high-priority arrivals cannot preempt an active batch and can starve low-priority work. Version routing is static; no hot swapping. Burst benchmark is not a production load test; tracemalloc excludes native allocations. Model accuracy is measured on a held-out subset of the built-in digits dataset.

Docker and GitHub Actions configuration are supplied but have not been executed in this environment. Benchmark timings depend on hardware and workload; rerun locally before drawing conclusions. This is an educational reference implementation; understand and modify it before representing it as your own work.
