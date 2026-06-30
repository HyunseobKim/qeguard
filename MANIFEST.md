# Repository Manifest

This manifest maps the public repository contents to demos and reproducibility checks.

| Path | Purpose |
| --- | --- |
| `README.md` | Repository overview, installation instructions, demo commands, and scope notes |
| `LICENSE` | MIT license file |
| `src/qe_guarded_reuse/parsing/qe_result_parser.py` | QE parsing and canonical summary generation used by the benchmark builder and parser demo |
| `src/qe_guarded_reuse/retrieval/knowledge_store.py` | SQLite-backed retrieval store and scoring logic used by benchmark evaluation |
| `src/qe_guarded_reuse/policy/autofill.py` | Guarded autofill policy kernel for relation checks, masking, and abstention |
| `src/qe_guarded_reuse/cli/build_public_mini_polymorph_dataset.py` | Benchmark dataset builder for public-structure projection |
| `src/qe_guarded_reuse/cli/qe_knowledge_benchmark.py` | Retrieval benchmark runner |
| `src/qe_guarded_reuse/cli/run_qe_structure_retrieval_package.py` | Generated report runner for the retrieval package |
| `src/qe_guarded_reuse/cli/evaluate_tio2_autofill_matrix.py` | Synthetic TiO2 autofill evaluation runner |
| `scripts/demo_qe_parse.py` | Minimal local QE parsing demonstration |
| `scripts/demo_retrieval.py` | Minimal local retrieval benchmark demonstration |
| `scripts/demo_guarded_autofill.py` | Minimal local guarded-autofill demonstration |
| `docs/public_mini_polymorph_v2_candidate_617f.md` | Benchmark corpus description and regeneration command |
| `docs/qe_guarded_reuse_field_registry.yaml` | Supporting policy registry |
| `docs/qe_summary_compatible_benchmark.schema.json` | Supporting benchmark schema |
| `data/benchmark_data/public_mini_polymorph_v2_candidate_617f.json` | Main `617f` benchmark corpus |
| `data/artifacts/operational_validation/tio2_autofill_execution_manifest.json` | Minimal TiO2 synthetic autofill validation manifest |

Benchmark result JSON files under `data/benchmark/` and generated benchmark reports under `docs/` are generated outputs and are not part of the Git-tracked source tree. Recreate them with the commands in `REPRODUCIBILITY.md` when needed.
