# QEGuard

QEGuard is a Python package for reproducible, guarded reuse of first-principles simulation records. It provides a Quantum ESPRESSO parser, a parsed-record retrieval store, a structure-aware benchmark runner, and a guarded autofill policy kernel that separates retrieval relevance from field-level transfer eligibility.

This repository is intentionally scoped to installable package code, command-line workflows, local demo scripts, tests, and minimal reproducibility inputs. It does not ship the production web interface or deployment infrastructure.

## Layout

- `src/qe_guarded_reuse/parsing`: QE parsing and canonical summary generation
- `src/qe_guarded_reuse/retrieval`: SQLite-backed retrieval store and benchmark helpers
- `src/qe_guarded_reuse/policy`: guarded autofill policy kernel
- `src/qe_guarded_reuse/cli`: package-local CLI entrypoints
- `scripts`: local demonstration scripts for parsing, retrieval, and guarded autofill
- `data/benchmark_data`: benchmark inputs
- `data/artifacts/operational_validation`: minimal TiO2 validation manifest
- `docs`: machine-readable registry/schema and benchmark notes

## Install

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

No external database, web server, or model server is required for the documented tests and demos.

## Demo Scripts

Parse a small QE-like stdout/XML pair and emit a canonical summary:

```bash
python scripts/demo_qe_parse.py --output demo_outputs/qe_parse_summary.json
```

Run the synthetic retrieval benchmark smoke example:

```bash
python scripts/demo_retrieval.py --output demo_outputs/synthetic_benchmark.json
```

Replay a local guarded-autofill decision that masks representation-sensitive fields:

```bash
python scripts/demo_guarded_autofill.py --output demo_outputs/guarded_autofill.json
```

## Main Commands

Run the synthetic smoke benchmark:

```bash
python -m qe_guarded_reuse.cli.qe_knowledge_benchmark --output tmp/synthetic_benchmark.json --top-k 1,3
```

Rebuild the structure-retrieval package report against the `617f` corpus:

```bash
python -m qe_guarded_reuse.cli.run_qe_structure_retrieval_package
```

Re-evaluate the TiO2 synthetic autofill matrix:

```bash
python -m qe_guarded_reuse.cli.evaluate_tio2_autofill_matrix
```

## Public Inputs / Outputs

- Inputs:
  - QE-parsed summary JSON
  - `data/benchmark_data/public_mini_polymorph_v2_candidate_617f.json`
  - `data/artifacts/operational_validation/tio2_autofill_execution_manifest.json`
- Outputs:
  - benchmark metrics JSON
  - markdown report
  - TiO2 autofill evaluation JSON and summary JSON

Generated metrics and reports are intentionally left out of Git.

## Scope Notes

- This package is the public release path for the parser, retrieval, and guarded-reuse policy.
- Infrastructure-dependent workflow execution is intentionally excluded.
- The autofill public contract is the policy-kernel output, centered on `selected_candidate`, `matched_parameters`, `widget_updates`, `withheld_fields`, `withheld_reasons`, and `abstain_reason`.

## License

The package is distributed under the MIT License. See `LICENSE`.
