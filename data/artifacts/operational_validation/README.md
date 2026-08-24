# Operational-validation inputs

This directory contains the fixed case definitions and fixture libraries used
to evaluate the strict guarded-reuse policy.

Committed inputs:

- `tio2_autofill_case_matrix.json`
- `tio2_autofill_fixture_library.json`
- `tio2_autofill_execution_manifest.json` (retained from the original release)
- `polymorph_family_breadth_case_matrix.json`
- `polymorph_family_breadth_fixture_library.json`

The TiO2 builder reconstructs the 52-case strict manifest from its source files:

```bash
python scripts/build_tio2_strict_validation.py
python -m qe_guarded_reuse.cli.evaluate_tio2_autofill_matrix
```

The breadth builder creates the 22-case SiO2/ZrO2 execution manifest, after
which the same evaluator is used:

```bash
python scripts/build_breadth_strict_validation.py
python -m qe_guarded_reuse.cli.evaluate_tio2_autofill_matrix \
  --manifest data/artifacts/operational_validation/polymorph_family_breadth_execution_manifest.json \
  --results data/artifacts/operational_validation/polymorph_family_breadth_eval_results.json \
  --summary data/artifacts/operational_validation/polymorph_family_breadth_eval_summary.json
```

Generated execution manifests, result files, and summaries are ignored by Git,
except for the retained TiO2 manifest. The evaluator's historical module name is
kept for compatibility; its CLI accepts either manifest.
