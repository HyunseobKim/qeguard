# Reproducibility guide

This guide regenerates the SoftwareX-facing software checks and numerical
outputs from a clean checkout. Generated results are not committed to the
repository.

## Python environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

Run the clean-checkout test suite and demonstrations:

```bash
python -m pytest
python scripts/demo_qe_parse.py --output demo_outputs/qe_parse_summary.json
python scripts/demo_retrieval.py --output demo_outputs/synthetic_benchmark.json
python scripts/demo_guarded_autofill.py --output demo_outputs/guarded_autofill.json
```

## Structure-retrieval benchmark

The committed `617f` JSON is the structural source corpus. The historical
`candidate` filename is retained for compatibility; the descriptor snapshot
used for manuscript-facing retrieval evaluation is reconstructed locally. Run:

```bash
python scripts/rebuild_independent_retrieval_descriptors.py
python scripts/verify_retrieval_input_invariance.py
python scripts/run_independent_retrieval_sensitivity.py
python -m qe_guarded_reuse.cli.qe_knowledge_benchmark \
  --output tmp/synthetic_benchmark.json --top-k 1,3
python -m qe_guarded_reuse.cli.run_qe_structure_retrieval_package
```

The committed corpus contains 5,777 records and 3,352 query cases. The
manuscript reports the independently evaluated metrics; those result JSON files
are not duplicated in this source repository. The independent reconstruction
preserves all formula gates, match labels, query flags, cell vectors, and atomic
positions used by the formula-gated StructureMatcher and SOAP comparisons, so
those two geometry calculations do not need to be repeated.

The expected independent S2 held-out test values are:

- released default Top-1 / same-polymorph / MRR / hard-negative FP:
  `0.837838 / 0.849850 / 0.881679 / 0.150150`;
- validation-selected `symmetry = 0.75`, `volume = 0.5` Top-1 /
  same-polymorph / MRR / hard-negative FP:
  `0.845345 / 0.852853 / 0.888665 / 0.147147`.

## Strict-policy matrices

Replay the committed 52-case TiO2 execution manifest:

```bash
python -m qe_guarded_reuse.cli.evaluate_tio2_autofill_matrix
```

To reconstruct its strict matrix and manifest before replaying it:

```bash
python scripts/build_tio2_strict_validation.py
python -m qe_guarded_reuse.cli.evaluate_tio2_autofill_matrix
```

Rebuild and replay the 22-case SiO2/ZrO2 breadth set:

```bash
python scripts/build_breadth_strict_validation.py
python -m qe_guarded_reuse.cli.evaluate_tio2_autofill_matrix \
  --manifest data/artifacts/operational_validation/polymorph_family_breadth_execution_manifest.json \
  --results data/artifacts/operational_validation/polymorph_family_breadth_eval_results.json \
  --summary data/artifacts/operational_validation/polymorph_family_breadth_eval_summary.json
```

Expected controlled-validation results are an eligible-field transfer recall of
1.0 and an unsafe-field transfer rate of 0.0 for both sets. TiO2 contains 201
eligible and 120 predefined ineligible field opportunities; the breadth set
contains 102 and 30, respectively. These are fixed software-validation cases,
not estimates over heterogeneous research archives.

## Quantum ESPRESSO calculations

Follow `experiments/qe_case_studies/README.md` from that directory. The workflow
builds Quantum ESPRESSO 7.5, obtains checksum-verified SSSP PBE Precision 1.3.0
pseudopotentials, and executes 85 SCF/DFPT calculations: 63 initial SCF cases,
16 anatase-TiO2 extensions, five Si Gamma-point DFPT calculations, and one
deliberately non-converged SCF negative control.

Raw results are written to `experiments/qe_case_studies/results/`; curated
manuscript-facing outputs are generated under
`data/artifacts/qe_case_studies/`. Both locations are ignored by Git, except for
their documentation.

The reported energy, force, and phonon thresholds measure numerical precision
relative to independently calculated references. They do not replace
downstream, property-specific convergence validation.
