# public_mini_polymorph_v2_candidate_617f

This document describes the expanded polymorph retrieval corpus included with the package.

- Dataset file: `data/benchmark_data/public_mini_polymorph_v2_candidate_617f.json`
- Source: public JARVIS structure records projected into the QE-summary-compatible schema
- Intended use: same-formula polymorph discrimination in a curated retrieval corpus

## Composition

- Total records: `5777`
- Formula families: `617`
- Total `match_group` buckets: `2824`
- Query-eligible `match_group` buckets: `1676`
- Corpus-only singleton distractor buckets: `1148`
- Query cases: `3352`

## Construction Rules

1. Build polymorph groups within each formula family.
2. Treat groups with at least `2` records as query-eligible groups.
3. Retain only formula families with at least `2` query-eligible groups.
4. Keep at most `10` records per query-eligible group and mark the first `2` as `query=true`.
5. Keep singleton polymorph groups in the same family only as corpus distractors, not positives.

The query-eligible portion contains `4629` records, and singleton distractors add `1148` records. All `3352` queries therefore come from families with same-formula hard negatives.

## Interpretation

This benchmark is not an open-world materials search benchmark. It is a curated polymorph retrieval benchmark designed to preserve same-formula discrimination pressure while increasing corpus size. Positives remain fixed to the same `match_group`, and singleton polymorph groups provide same-family distractors.

## Regeneration

Run the package benchmark against the tracked corpus:

```bash
python -m qe_guarded_reuse.cli.qe_knowledge_benchmark \
  --cases-json data/benchmark_data/public_mini_polymorph_v2_candidate_617f.json \
  --modes formula_only,structure_only_core \
  --output data/benchmark/public_mini_polymorph_v2_candidate_617f.core_results.json
```

`data/benchmark/` is a generated-output directory and is intentionally not tracked in Git.
