# public_mini_polymorph_v2_candidate_617f

This document describes the expanded polymorph retrieval corpus used as the main retrieval benchmark for the SoftwareX release.

- Dataset file: `data/benchmark_data/public_mini_polymorph_v2_candidate_617f.json`
- Source: public JARVIS structure records projected into the QE-summary-compatible schema
- Intended use: same-formula polymorph discrimination in a larger curated retrieval corpus

## Frozen Composition

- Total records: `5777`
- Formula families: `617`
- Total `match_group` buckets: `2824`
- Query-eligible `match_group` buckets: `1676`
- Corpus-only singleton distractor buckets: `1148`
- Query cases: `3352`

Construction rules:

1. Build polymorph groups within each formula family.
2. Treat groups with at least `2` records as query-eligible groups.
3. Retain only formula families with at least `2` query-eligible groups.
4. Keep at most `10` records per query-eligible group and mark the first `2` as `query=true`.
5. Keep singleton polymorph groups in the same family only as corpus distractors, not positives.

The query-eligible portion contains `4629` records, and singleton distractors add `1148` records. All `3352` queries therefore come from families with same-formula hard negatives and represent actual polymorph-discrimination cases.

## Design Interpretation

This benchmark is not an open-world materials search benchmark. It is an expanded curated polymorph retrieval benchmark designed to preserve same-formula discrimination pressure while increasing corpus size. Positives remain fixed to the same `match_group`, and singleton polymorph groups provide same-family distractors.

## Main Results Snapshot

| Method | Top-1 | Same-Polymorph | Hard-Neg FP | MRR |
| --- | ---: | ---: | ---: | ---: |
| `formula_only` | 0.445 | 0.483 | 0.517 | 0.567 |
| `pymatgen StructureMatcher` + formula gate | 0.761 | 0.761 | 0.239 | 0.815 |
| `SOAP` + cosine + formula gate | 0.784 | 0.784 | 0.216 | 0.844 |
| `spacegroup_only` | 0.821 | 0.827 | 0.173 | 0.867 |
| `symmetry_only` | 0.824 | 0.830 | 0.170 | 0.870 |
| `structure_only_core` | **0.837** | **0.844** | **0.156** | **0.882** |

Headline interpretation:

- `structure_only_core` improves same-polymorph accuracy from `0.483` to `0.844` relative to `formula_only` in the manuscript-facing independent rebuild.
- Same-formula hard-negative top-1 error drops from `0.517` to `0.156`.
- Formula-gated SOAP and formula-gated StructureMatcher are retained as external comparators.
- Space-group and symmetry-only controls show that the task is strongly symmetry-dominant.

The independent reconstruction preserves all `5777` formulas, match-group labels,
query flags, cell vectors, and atomic positions exactly. StructureMatcher and SOAP
consume only these unchanged fields in the formula-gated comparisons, so their
reported values are retained without repeating either geometry calculation. Run
`scripts/verify_retrieval_input_invariance.py` to replay this check.

## Uncertainty Summary

`data/benchmark/public_mini_polymorph_v2_candidate_617f.core_results.json` includes query-case bootstrap intervals for the package-local core rerun. The manuscript-facing table above uses the independent rebuild and comparator artifacts.

- Resample unit: `query_case`
- Resamples: `200`
- Confidence level: `95%`
- Seed: `7`

Key intervals:

- `formula_only` same-polymorph accuracy: `0.467 - 0.500`
- `structure_only_core` same-polymorph accuracy: `0.896 - 0.916`
- `formula_only` hard-negative FP: `0.500 - 0.533`
- `structure_only_core` hard-negative FP: `0.084 - 0.104`

## Held-Out Grid Sensitivity

`data/benchmark/public_mini_polymorph_v2_candidate_617f.independent_grid_symmetry_volume_sensitivity.json` records a family-held-out grid search over the `symmetry` and `volume` group scales on the independent descriptors.

- Split families: train `371`, validation `123`, test `123`
- Search space:
  - `symmetry` scale in `{0.5, 0.75, 1.0, 1.25, 1.5}`
  - `volume` scale in `{0.5, 0.75, 1.0, 1.25, 1.5}`
- Total configs: `25`
- Visited configs: `25`
- Selected scales: `symmetry = 0.75`, `volume = 0.5`, all other groups fixed at `1.0`

Validation deltas over default:

- same-polymorph accuracy: `0.855 -> 0.858`
- hard-negative FP: `0.145 -> 0.142`
- MRR: `0.890 -> 0.895`
- top-1 accuracy: `0.847 -> 0.852`

Test deltas over default:

- same-polymorph accuracy: `0.850 -> 0.853`
- hard-negative FP: `0.150 -> 0.147`
- MRR: `0.882 -> 0.889`
- top-1 accuracy: `0.838 -> 0.845`

The independent reconstruction changes the direction of the selected symmetry
adjustment relative to the source-supplied descriptor analysis. This result is
reported as a coefficient-sensitivity check, not as evidence for a uniquely
optimal coefficient vector.

`data/benchmark/public_mini_polymorph_v2_candidate_617f.independent_volume_fingerprint_swap_sensitivity.json` records the supplementary two-term sensitivity row with `volume_per_atom = 0.12` and `fingerprint = 0.25`.

## Execution References

Core benchmark:

```bash
python -m qe_guarded_reuse.cli.qe_knowledge_benchmark \
  --cases-json data/benchmark_data/public_mini_polymorph_v2_candidate_617f.json \
  --modes formula_only,structure_only_core \
  --output data/benchmark/public_mini_polymorph_v2_candidate_617f.core_results.json
```

Package report:

```bash
python -m qe_guarded_reuse.cli.run_qe_structure_retrieval_package
```

Independent descriptor reconstruction, comparator-input verification, and S2
sensitivity replay:

```bash
python scripts/rebuild_independent_retrieval_descriptors.py
python scripts/verify_retrieval_input_invariance.py
python scripts/run_independent_retrieval_sensitivity.py
```

## Relation to `v1`

- `public_mini_polymorph_v1` remains a smaller curated legacy subset.
- The main structure retrieval claim should be read against `v2_candidate_617f`.
