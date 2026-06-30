# Reproducibility Guide

This guide lists the commands expected to reproduce the package checks and generated artifacts from a clean checkout.

## Environment

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

## Smoke Tests

```bash
python -m pytest
```

## Local Demos

```bash
python scripts/demo_qe_parse.py --output demo_outputs/qe_parse_summary.json
python scripts/demo_retrieval.py --output demo_outputs/synthetic_benchmark.json
python scripts/demo_guarded_autofill.py --output demo_outputs/guarded_autofill.json
```

## Benchmark Commands

```bash
python -m qe_guarded_reuse.cli.qe_knowledge_benchmark --output tmp/synthetic_benchmark.json --top-k 1,3
python -m qe_guarded_reuse.cli.run_qe_structure_retrieval_package
python -m qe_guarded_reuse.cli.evaluate_tio2_autofill_matrix
```

Benchmark result JSON files and generated benchmark reports are outputs. The tracked benchmark input is `data/benchmark_data/public_mini_polymorph_v2_candidate_617f.json`; generated result files are written under `data/benchmark/`.

## Expected Values

- Polymorph corpus: 5,777 records and 3,352 query cases.
- TiO2 guarded-autofill unsafe-transfer rate: 0.0.
