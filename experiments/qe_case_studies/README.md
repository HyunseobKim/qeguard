# Quantum ESPRESSO case studies

This package builds Quantum ESPRESSO 7.5 from its official source tag and runs
small, property-scoped calculations for QEGuard. The systems are Si in the
diamond structure, face-centered-cubic Al, rocksalt MgO, monolayer 2H-MoS2, and
anatase TiO2. The API-backed subset is outside the scope of this evaluation.

The calculations distinguish numerical precision from physical accuracy. SCF
completion alone is not validation for a different observable. A record is
eligible as a starting point only when its method signature, pseudopotential
identity, scientific objective, accuracy evidence, and boundary conditions are
compatible with the target.

## Systems and checks

- Si: same-objective reuse, cell-representation-dependent k-point sampling, and SCF-to-phonon abstention
- Al: metallic occupations and DOS-to-SCF workflow incompatibility
- MgO: SCF completion versus force-specific cutoff validation
- monolayer MoS2: two-dimensional primitive/supercell k-point transfer
- anatase TiO2: objective-specific energy/force evidence and primitive/conventional-cell transfer

## Local execution

From this directory:

```bash
docker compose build qe
docker compose run --rm qe python3 scripts/fetch_sssp.py
docker compose run --rm qe python3 scripts/run_study.py --suite smoke
docker compose run --rm qe python3 scripts/run_study.py --suite pilot
docker compose run --rm qe python3 scripts/run_study.py --suite tio2
docker compose run --rm qe python3 scripts/run_phonon.py
docker compose run --rm qe python3 scripts/run_nonconverged_trap.py
docker compose run --rm qe python3 scripts/analyze_pilot.py
docker compose run --rm qe python3 scripts/analyze_tio2_extension.py
docker compose run --rm qe python3 scripts/evaluate_guardrail_strategies.py
docker compose run --rm qe python3 scripts/build_release_artifact.py
docker compose build test
docker compose run --rm test python3 -m pytest -q
```

List or select calculations with:

```bash
docker compose run --rm qe python3 scripts/run_study.py --suite pilot --list
docker compose run --rm qe python3 scripts/run_study.py --suite pilot --task mos2_primitive_k12
```

Completed calculations are cached under `work/<task_id>/`. Pass `--force` or
remove one task directory to rerun that task. Aggregate JSON and CSV files are
written under `results/`; the final command creates the curated evidence block
under `data/artifacts/qe_case_studies/`. These generated paths are not tracked.

## Source and pseudopotential integrity

The container downloads the pinned QE source archive using standard TLS and
verifies its SHA-256 before extraction. `scripts/fetch_sssp.py` downloads fixed
SSSP 1.3.0 PBE Precision metadata and archives from Materials Cloud, verifies
the published archive checksums, extracts only Al, Mg, Mo, O, S, Si, and Ti,
verifies the per-file MD5 values, and records SHA-256 identities locally.

If a managed network inserts a private certificate, install its certificate
authority in the container. For pseudopotential acquisition only, the following
explicit local override is available; checksum verification remains mandatory:

```bash
docker compose run --rm -e QE_SSSP_INSECURE_TLS=1 qe python3 scripts/fetch_sssp.py
```

The pseudopotentials are not committed. Review the SSSP archive license and the
licenses of the selected source files before redistribution.

## Interpretation

The smoke suite checks the container, structures, pseudopotentials, and parser.
The pilot and TiO2 suites provide independently referenced energy and force
convergence curves. `run_phonon.py` adds the Si DFPT comparison with the stated
acoustic sum rule. `run_nonconverged_trap.py` creates a negative control by
limiting SCF to one electronic iteration. The strategy evaluator compares
unrestricted transfer from the highest-ranked record with the strict policy on
fixed eligibility labels. Reciprocal-spacing-derived meshes remain starting
values and require target-side convergence confirmation.
