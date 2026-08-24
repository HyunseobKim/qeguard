from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RAW_PATH = RESULTS_DIR / "pilot_raw_results.json"
ENERGY_TOLERANCE_MEV_PER_ATOM = 1.0
FORCE_TOLERANCE_EV_PER_A = 0.01


def _load() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    payload = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    rows = {str(row["task_id"]): row for row in payload.get("cases") or []}
    failures = [task_id for task_id, row in rows.items() if not row.get("success")]
    if failures:
        raise RuntimeError(f"Pilot contains failed QE tasks: {failures}")
    return payload, rows


def _max_force_difference(left: dict[str, Any], right: dict[str, Any]) -> float:
    left_vectors = left.get("force_vectors_eV_per_A") or []
    right_vectors = right.get("force_vectors_eV_per_A") or []
    if len(left_vectors) != len(right_vectors) or not left_vectors:
        raise ValueError("Force vectors are missing or have incompatible shapes")
    return max(
        abs(float(left_value) - float(right_value))
        for left_vector, right_vector in zip(left_vectors, right_vectors)
        for left_value, right_value in zip(left_vector, right_vector)
    )


def _scan(
    *,
    scan_id: str,
    objective: str,
    task_ids: list[str],
    rows: dict[str, dict[str, Any]],
    parameter: Callable[[dict[str, Any]], float],
    reference_task_id: str,
    error: Callable[[dict[str, Any], dict[str, Any]], float],
    tolerance: float,
    error_unit: str,
) -> dict[str, Any]:
    reference = rows[reference_task_id]
    scan_rows = []
    for task_id in task_ids:
        row = rows[task_id]
        error_value = error(row, reference)
        scan_rows.append(
            {
                "task_id": task_id,
                "parameter": parameter(row),
                "error": error_value,
                "passes_tolerance": error_value <= tolerance,
                "qe_wall_seconds": row.get("qe_wall_seconds"),
                "pw_gvectors": row.get("pw_gvectors"),
                "irreducible_kpoints": row.get("irreducible_kpoints"),
                "max_periodic_reciprocal_spacing_Ainv": row.get(
                    "max_periodic_reciprocal_spacing_Ainv"
                ),
            }
        )
    scan_rows.sort(key=lambda item: item["parameter"])
    sustained_task_id = reference_task_id
    for index, row in enumerate(scan_rows):
        if all(item["passes_tolerance"] for item in scan_rows[index:]):
            sustained_task_id = str(row["task_id"])
            break
    return {
        "scan_id": scan_id,
        "objective": objective,
        "reference_task_id": reference_task_id,
        "tolerance": tolerance,
        "error_unit": error_unit,
        "minimum_sustained_task_id": sustained_task_id,
        "rows": scan_rows,
    }


def _energy_error_mev(left: dict[str, Any], right: dict[str, Any]) -> float:
    return abs(
        float(left["total_energy_eV_per_atom"])
        - float(right["total_energy_eV_per_atom"])
    ) * 1000.0


def _representation_checks(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    si_naive_left = rows["si_primitive_k7_representation_trap"]
    si_naive_right = rows["si_conventional_k7"]
    si_matched_left = rows["si_primitive_k12"]
    si_matched_right = rows["si_conventional_k7"]
    silicon = {
        "naive_same_grid": {
            "tasks": ["si_primitive_k7_representation_trap", "si_conventional_k7"],
            "energy_difference_meV_per_atom": _energy_error_mev(si_naive_left, si_naive_right),
            "spacing_Ainv": [
                si_naive_left["max_periodic_reciprocal_spacing_Ainv"],
                si_naive_right["max_periodic_reciprocal_spacing_Ainv"],
            ],
        },
        "reciprocal_spacing_matched": {
            "tasks": ["si_primitive_k12", "si_conventional_k7"],
            "energy_difference_meV_per_atom": _energy_error_mev(
                si_matched_left, si_matched_right
            ),
            "spacing_Ainv": [
                si_matched_left["max_periodic_reciprocal_spacing_Ainv"],
                si_matched_right["max_periodic_reciprocal_spacing_Ainv"],
            ],
        },
    }

    mos2_pairs = []
    for supercell_grid in (2, 3, 4, 5, 6):
        primitive_grid = 2 * supercell_grid
        primitive = rows[f"mos2_primitive_k{primitive_grid}"]
        supercell = rows[f"mos2_supercell_k{supercell_grid}"]
        mos2_pairs.append(
            {
                "primitive_task_id": primitive["task_id"],
                "supercell_task_id": supercell["task_id"],
                "energy_difference_meV_per_atom": _energy_error_mev(primitive, supercell),
                "spacing_difference_Ainv": abs(
                    float(primitive["max_periodic_reciprocal_spacing_Ainv"])
                    - float(supercell["max_periodic_reciprocal_spacing_Ainv"])
                ),
            }
        )
    copied = rows["mos2_supercell_k6"]
    derived = rows["mos2_supercell_k3"]
    mos2 = {
        "reciprocal_spacing_matched_pairs": mos2_pairs,
        "primitive_k6_to_supercell": {
            "naive_copied_target": "mos2_supercell_k6",
            "derived_target": "mos2_supercell_k3",
            "naive_to_derived_qe_wall_ratio": float(copied["qe_wall_seconds"])
            / float(derived["qe_wall_seconds"]),
            "naive_to_derived_irreducible_kpoint_ratio": float(copied["irreducible_kpoints"])
            / float(derived["irreducible_kpoints"]),
            "energy_difference_meV_per_atom": _energy_error_mev(copied, derived),
        },
    }
    return {"silicon": silicon, "mos2": mos2}


def _initialization_replay(scan: dict[str, Any]) -> dict[str, Any]:
    selected_task_id = str(scan["minimum_sustained_task_id"])
    selected_index = next(
        index for index, row in enumerate(scan["rows"]) if row["task_id"] == selected_task_id
    )
    ladder = scan["rows"][: selected_index + 1]
    selected = scan["rows"][selected_index]
    ladder_wall = sum(float(row.get("qe_wall_seconds") or 0.0) for row in ladder)
    selected_wall = float(selected.get("qe_wall_seconds") or 0.0)
    return {
        "scan_id": scan["scan_id"],
        "selected_verified_start": selected_task_id,
        "cold_start_ladder_task_ids": [row["task_id"] for row in ladder],
        "cold_start_ladder_runs": len(ladder),
        "verified_start_confirmation_runs": 1,
        "preliminary_runs_avoided": max(0, len(ladder) - 1),
        "observed_ladder_qe_wall_seconds": ladder_wall,
        "observed_verified_start_qe_wall_seconds": selected_wall,
        "observed_preliminary_qe_wall_seconds_avoided": max(0.0, ladder_wall - selected_wall),
        "interpretation": "Retrospective initialization replay; the independently verified reference remains part of the study and is not replaced by reuse.",
    }


def main() -> int:
    payload, rows = _load()
    scans = [
        _scan(
            scan_id="si_cutoff_energy",
            objective="total_energy",
            task_ids=[f"si_primitive_ecut_{scale}" for scale in ("0.6", "0.8", "1.0", "1.2", "1.4")],
            rows=rows,
            parameter=lambda row: float(row["ecutwfc_Ry"]),
            reference_task_id="si_primitive_ecut_1.4",
            error=_energy_error_mev,
            tolerance=ENERGY_TOLERANCE_MEV_PER_ATOM,
            error_unit="meV/atom",
        ),
        _scan(
            scan_id="si_primitive_kgrid_energy",
            objective="total_energy",
            task_ids=[f"si_primitive_k{grid}" for grid in (4, 6, 8, 10, 12, 14)],
            rows=rows,
            parameter=lambda row: float(row["kgrid"][0]),
            reference_task_id="si_primitive_k14",
            error=_energy_error_mev,
            tolerance=ENERGY_TOLERANCE_MEV_PER_ATOM,
            error_unit="meV/atom",
        ),
        _scan(
            scan_id="si_conventional_kgrid_energy",
            objective="total_energy",
            task_ids=[f"si_conventional_k{grid}" for grid in (3, 4, 5, 6, 7)],
            rows=rows,
            parameter=lambda row: float(row["kgrid"][0]),
            reference_task_id="si_conventional_k7",
            error=_energy_error_mev,
            tolerance=ENERGY_TOLERANCE_MEV_PER_ATOM,
            error_unit="meV/atom",
        ),
        _scan(
            scan_id="al_kgrid_energy",
            objective="total_energy",
            task_ids=[f"al_scf_k{grid}" for grid in (6, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40)],
            rows=rows,
            parameter=lambda row: float(row["kgrid"][0]),
            reference_task_id="al_scf_k40",
            error=_energy_error_mev,
            tolerance=ENERGY_TOLERANCE_MEV_PER_ATOM,
            error_unit="meV/atom",
        ),
        _scan(
            scan_id="mgo_cutoff_force",
            objective="forces",
            task_ids=[f"mgo_force_ecut_{scale}" for scale in ("0.25", "0.35", "0.50", "0.65", "0.80", "1.00", "1.20", "1.40")],
            rows=rows,
            parameter=lambda row: float(row["ecutwfc_Ry"]),
            reference_task_id="mgo_force_ecut_1.40",
            error=_max_force_difference,
            tolerance=FORCE_TOLERANCE_EV_PER_A,
            error_unit="eV/angstrom",
        ),
        _scan(
            scan_id="mgo_kgrid_force",
            objective="forces",
            task_ids=[f"mgo_force_k{grid}" for grid in (2, 4, 6, 8, 10)],
            rows=rows,
            parameter=lambda row: float(row["kgrid"][0]),
            reference_task_id="mgo_force_k10",
            error=_max_force_difference,
            tolerance=FORCE_TOLERANCE_EV_PER_A,
            error_unit="eV/angstrom",
        ),
        _scan(
            scan_id="mos2_cutoff_energy",
            objective="total_energy",
            task_ids=[f"mos2_primitive_ecut_{scale}" for scale in ("0.70", "0.85", "1.00", "1.20")],
            rows=rows,
            parameter=lambda row: float(row["ecutwfc_Ry"]),
            reference_task_id="mos2_primitive_ecut_1.20",
            error=_energy_error_mev,
            tolerance=ENERGY_TOLERANCE_MEV_PER_ATOM,
            error_unit="meV/atom",
        ),
        _scan(
            scan_id="mos2_primitive_kgrid_energy",
            objective="total_energy",
            task_ids=[f"mos2_primitive_k{grid}" for grid in (4, 6, 8, 10, 12, 15)],
            rows=rows,
            parameter=lambda row: float(row["kgrid"][0]),
            reference_task_id="mos2_primitive_k15",
            error=_energy_error_mev,
            tolerance=ENERGY_TOLERANCE_MEV_PER_ATOM,
            error_unit="meV/atom",
        ),
        _scan(
            scan_id="mos2_supercell_kgrid_energy",
            objective="total_energy",
            task_ids=[f"mos2_supercell_k{grid}" for grid in (2, 3, 4, 5, 6)],
            rows=rows,
            parameter=lambda row: float(row["kgrid"][0]),
            reference_task_id="mos2_supercell_k6",
            error=_energy_error_mev,
            tolerance=ENERGY_TOLERANCE_MEV_PER_ATOM,
            error_unit="meV/atom",
        ),
    ]
    degauss_rows = [rows[f"al_scf_degauss_{suffix}"] for suffix in ("0p005", "0p01", "0p02", "0p04")]
    energies = [float(row["total_energy_eV_per_atom"]) for row in degauss_rows]
    analysis = {
        "study_id": payload.get("study_id"),
        "qe_version": payload.get("qe_version"),
        "raw_results_sha256": hashlib.sha256(RAW_PATH.read_bytes()).hexdigest(),
        "successful_cases": len(rows),
        "total_qe_wall_seconds": sum(float(row.get("qe_wall_seconds") or 0.0) for row in rows.values()),
        "thresholds": {
            "energy_meV_per_atom": ENERGY_TOLERANCE_MEV_PER_ATOM,
            "force_eV_per_A": FORCE_TOLERANCE_EV_PER_A,
        },
        "scans": scans,
        "initialization_replays": [
            _initialization_replay(scan)
            for scan in scans
            if scan["scan_id"] in {
                "si_cutoff_energy",
                "mgo_cutoff_force",
                "mos2_cutoff_energy",
            }
        ],
        "representation_checks": _representation_checks(rows),
        "al_smearing_sensitivity": {
            "task_ids": [row["task_id"] for row in degauss_rows],
            "energy_range_meV_per_atom": (max(energies) - min(energies)) * 1000.0,
            "dos_tetrahedra_task_id": "al_dos_tetrahedra",
            "interpretation": "Occupation and degauss values are workflow-sensitive; the DOS-tagged precedent is not total-energy convergence evidence.",
        },
    }
    json_path = RESULTS_DIR / "pilot_analysis.json"
    json_path.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    csv_path = RESULTS_DIR / "pilot_convergence_rows.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "scan_id",
                "objective",
                "task_id",
                "parameter",
                "error",
                "error_unit",
                "tolerance",
                "passes_tolerance",
                "qe_wall_seconds",
                "pw_gvectors",
                "irreducible_kpoints",
                "max_periodic_reciprocal_spacing_Ainv",
            ),
        )
        writer.writeheader()
        for scan in scans:
            for row in scan["rows"]:
                writer.writerow(
                    {
                        "scan_id": scan["scan_id"],
                        "objective": scan["objective"],
                        "error_unit": scan["error_unit"],
                        "tolerance": scan["tolerance"],
                        **row,
                    }
                )
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
