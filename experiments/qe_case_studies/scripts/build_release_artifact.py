from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RELEASE_ROOT = ROOT.parents[1]
RESULTS_DIR = ROOT / "results"
TARGET_DIR = RELEASE_ROOT / "data" / "artifacts" / "qe_case_studies"


def _read_json(name: str) -> dict[str, Any]:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    input_names = (
        "pilot_raw_results.json",
        "pilot_analysis.json",
        "si_phonon_results.json",
        "nonconverged_trap_result.json",
        "guardrail_strategy_results.json",
        "tio2_raw_results.json",
        "tio2_extension_analysis.json",
    )
    payloads = {name: _read_json(name) for name in input_names}
    for name, payload in payloads.items():
        _write_json(TARGET_DIR / name, payload)

    target_csvs: list[Path] = []
    for csv_name in ("pilot_convergence_rows.csv", "tio2_raw_results.csv"):
        source_csv = RESULTS_DIR / csv_name
        csv_rows = list(csv.DictReader(source_csv.open(encoding="utf-8")))
        target_csv = TARGET_DIR / source_csv.name
        with target_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)
        target_csvs.append(target_csv)

    pilot = payloads["pilot_raw_results.json"]
    analysis = payloads["pilot_analysis.json"]
    phonon = payloads["si_phonon_results.json"]
    trap = payloads["nonconverged_trap_result.json"]
    guardrail = payloads["guardrail_strategy_results.json"]
    tio2 = payloads["tio2_raw_results.json"]
    tio2_analysis = payloads["tio2_extension_analysis.json"]
    pseudos = json.loads((ROOT / "pseudos" / "selected_manifest.json").read_text(encoding="utf-8"))
    scan_minima = {
        scan["scan_id"]: scan["minimum_sustained_task_id"]
        for scan in [*analysis["scans"], *tio2_analysis["scans"]]
    }
    tio2_scan_rows = {
        str(row["task_id"]): row
        for scan in tio2_analysis["scans"]
        for row in scan["rows"]
    }
    phonon_errors = [float(row["max_frequency_error_cm-1"]) for row in phonon["cases"]]
    phonon_wall = sum(
        float(row.get("scf_qe_wall_seconds") or 0.0)
        + float(row.get("ph_qe_wall_seconds") or 0.0)
        for row in phonon["cases"]
    )
    headline = {
        "study_id": "qeguard_real_qe_case_studies_v1",
        "scope": "Actual small Quantum ESPRESSO calculations; the eight-case API-backed subset is excluded.",
        "software": {
            "quantum_espresso_version": pilot["qe_version"],
            "container": "experiments/qe_case_studies/Dockerfile",
            "mpi_processes": 2,
            "omp_threads": 1,
        },
        "pseudopotential_provenance": {
            "library": pseudos["family"],
            "version": pseudos["version"],
            "archive_sha256": pseudos["archive_sha256"],
            "elements": pseudos["elements"],
        },
        "actual_qe_calculations": {
            "pilot_cases": len(pilot["cases"]),
            "tio2_extension_cases": len(tio2["cases"]),
            "si_dfpt_cases": len(phonon["cases"]),
            "nonconverged_trap_cases": 1,
            "total": len(pilot["cases"]) + len(tio2["cases"]) + len(phonon["cases"]) + 1,
            "total_qe_wall_seconds": (
                analysis["total_qe_wall_seconds"]
                + sum(float(row.get("qe_wall_seconds") or 0.0) for row in tio2["cases"])
                + phonon_wall
                + float(trap.get("qe_wall_seconds") or 0.0)
            ),
        },
        "independent_numerical_thresholds": {
            **analysis["thresholds"],
            "si_gamma_phonon_cm-1": phonon["absolute_tolerance_cm-1"],
        },
        "minimum_sustained_settings": scan_minima,
        "key_observations": {
            "si_naive_same_grid_energy_difference_meV_per_atom": analysis["representation_checks"]["silicon"]["naive_same_grid"]["energy_difference_meV_per_atom"],
            "si_spacing_matched_energy_difference_meV_per_atom": analysis["representation_checks"]["silicon"]["reciprocal_spacing_matched"]["energy_difference_meV_per_atom"],
            "mos2_naive_to_derived_qe_wall_ratio": analysis["representation_checks"]["mos2"]["primitive_k6_to_supercell"]["naive_to_derived_qe_wall_ratio"],
            "mos2_naive_to_derived_energy_difference_meV_per_atom": analysis["representation_checks"]["mos2"]["primitive_k6_to_supercell"]["energy_difference_meV_per_atom"],
            "tio2_naive_to_derived_qe_wall_ratio": tio2_analysis["representation_transfer"]["copied_to_derived_qe_wall_ratio"],
            "tio2_naive_copied_energy_error_meV_per_atom": tio2_analysis["representation_transfer"]["naive_copied_energy_error_meV_per_atom"],
            "tio2_derived_energy_error_meV_per_atom": tio2_analysis["representation_transfer"]["derived_energy_error_meV_per_atom"],
            "tio2_37p5Ry_energy_error_meV_per_atom": tio2_scan_rows["tio2_primitive_ecut_0.50"]["error"],
            "tio2_75Ry_energy_error_meV_per_atom": tio2_scan_rows["tio2_primitive_ecut_1.00"]["error"],
            "tio2_37p5Ry_force_error_eV_per_A": tio2_scan_rows["tio2_force_ecut_0.50"]["error"],
            "tio2_k4_energy_error_meV_per_atom": tio2_scan_rows["tio2_primitive_k4"]["error"],
            "mgo_low_cutoff_force_error_eV_per_A": 0.0730157362716594,
            "si_max_asr_phonon_error_cm-1": max(phonon_errors),
            "nonconverged_trap_returncode": trap["returncode"],
            "nonconverged_trap_job_done": trap["qe_job_done"],
            "nonconverged_trap_detected": trap["trap_observed"],
        },
        "guardrail_ablation": guardrail["strategies"],
        "initialization_replays": [
            *analysis["initialization_replays"],
            *tio2_analysis["initialization_replays"],
        ],
        "interpretation": [
            "QEGuard proposes conservative starting values within a compatible method, objective, and accuracy profile.",
            "The released policy does not replace property-specific convergence studies or certify scientific accuracy.",
            "Reciprocal-spacing-derived meshes are labeled as initial values requiring downstream convergence checks.",
        ],
        "artifact_sha256": {
            name: _sha256(TARGET_DIR / name) for name in input_names
        },
    }
    for target_csv in target_csvs:
        headline["artifact_sha256"][target_csv.name] = _sha256(target_csv)
    _write_json(TARGET_DIR / "headline_summary.json", headline)
    print(f"wrote curated case-study artifacts to {TARGET_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
