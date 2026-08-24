# Generated Quantum ESPRESSO case-study outputs

The workflow in `experiments/qe_case_studies/` generates the numerical evidence
used in the revision. Result files are intentionally not tracked because they
can be reconstructed from the committed study manifest, scripts, container
definition, and checksum-verified external inputs.

Running `scripts/build_release_artifact.py` generates the following files here:

- `headline_summary.json`: manuscript-facing values, provenance, and hashes
- `pilot_raw_results.json`: parsed SCF results and method signatures
- `pilot_analysis.json`: convergence, representation, and initialization analyses
- `pilot_convergence_rows.csv`: tabular pilot convergence data
- `tio2_raw_results.json` and `tio2_raw_results.csv`: anatase-TiO2 extension data
- `tio2_extension_analysis.json`: TiO2 convergence and representation analyses
- `si_phonon_results.json`: Gamma-point DFPT frequencies after the stated acoustic sum rule
- `nonconverged_trap_result.json`: return-code-zero SCF non-convergence negative control
- `guardrail_strategy_results.json`: unrestricted top-ranked transfer versus strict-policy comparison

The complete command sequence and interpretation limits are documented in
`experiments/qe_case_studies/README.md`. Numerical thresholds assess precision
relative to independently calculated references; they do not establish
experimental accuracy.
