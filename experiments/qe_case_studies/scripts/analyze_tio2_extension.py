from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RAW_PATH = RESULTS_DIR / "tio2_raw_results.json"
OUTPUT_PATH = RESULTS_DIR / "tio2_extension_analysis.json"
ENERGY_TOLERANCE_MEV_PER_ATOM = 1.0
FORCE_TOLERANCE_EV_PER_A = 0.01


def _load() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    payload = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    rows = {str(row["task_id"]): row for row in payload.get("cases") or []}
    expected = {
        *(f"tio2_primitive_ecut_{scale}" for scale in ("0.50", "0.67", "0.80", "1.00", "1.20")),
        *(f"tio2_primitive_k{grid}" for grid in (4, 6, 8, 12)),
        *(f"tio2_conventional_{label}" for label in ("copied", "derived", "reference")),
        *(f"tio2_force_ecut_{scale}" for scale in ("0.50", "0.80", "1.00", "1.20")),
    }
    missing = sorted(expected - rows.keys())
    failures = sorted(task_id for task_id in expected & rows.keys() if not rows[task_id].get("success"))
    if missing or failures:
        raise RuntimeError(f"Incomplete TiO2 suite: missing={missing}, failed={failures}")
    return payload, rows


def _energy_error_mev(left: dict[str, Any], right: dict[str, Any]) -> float:
    return abs(
        float(left["total_energy_eV_per_atom"])
        - float(right["total_energy_eV_per_atom"])
    ) * 1000.0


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
                "irreducible_kpoints": row.get("irreducible_kpoints"),
                "max_periodic_reciprocal_spacing_Ainv": row.get(
                    "max_periodic_reciprocal_spacing_Ainv"
                ),
            }
        )
    scan_rows.sort(key=lambda item: item["parameter"])
    sustained = reference_task_id
    for index, row in enumerate(scan_rows):
        if all(item["passes_tolerance"] for item in scan_rows[index:]):
            sustained = str(row["task_id"])
            break
    return {
        "scan_id": scan_id,
        "objective": objective,
        "reference_task_id": reference_task_id,
        "tolerance": tolerance,
        "error_unit": error_unit,
        "minimum_sustained_task_id": sustained,
        "rows": scan_rows,
    }


def _initialization_replay(scan: dict[str, Any]) -> dict[str, Any]:
    selected_id = str(scan["minimum_sustained_task_id"])
    selected_index = next(
        index for index, row in enumerate(scan["rows"]) if row["task_id"] == selected_id
    )
    ladder = scan["rows"][: selected_index + 1]
    selected = scan["rows"][selected_index]
    ladder_wall = sum(float(row.get("qe_wall_seconds") or 0.0) for row in ladder)
    selected_wall = float(selected.get("qe_wall_seconds") or 0.0)
    return {
        "scan_id": scan["scan_id"],
        "selected_verified_start": selected_id,
        "cold_start_ladder_task_ids": [row["task_id"] for row in ladder],
        "cold_start_ladder_runs": len(ladder),
        "verified_start_confirmation_runs": 1,
        "preliminary_runs_avoided": max(0, len(ladder) - 1),
        "observed_ladder_qe_wall_seconds": ladder_wall,
        "observed_verified_start_qe_wall_seconds": selected_wall,
        "observed_preliminary_qe_wall_seconds_avoided": max(0.0, ladder_wall - selected_wall),
        "interpretation": (
            "Retrospective initialization replay only; the independently verified "
            "reference is retained and reuse does not replace convergence testing."
        ),
    }


def _representation(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    copied = rows["tio2_conventional_copied"]
    derived = rows["tio2_conventional_derived"]
    reference = rows["tio2_conventional_reference"]
    copied_wall = float(copied.get("qe_wall_seconds") or 0.0)
    derived_wall = float(derived.get("qe_wall_seconds") or 0.0)
    return {
        "source_primitive_grid": [10, 10, 10],
        "naive_copied_target": "tio2_conventional_copied",
        "reciprocal_spacing_derived_target": "tio2_conventional_derived",
        "independent_reference_target": "tio2_conventional_reference",
        "naive_copied_energy_error_meV_per_atom": _energy_error_mev(copied, reference),
        "derived_energy_error_meV_per_atom": _energy_error_mev(derived, reference),
        "copied_to_derived_qe_wall_ratio": copied_wall / derived_wall,
        "copied_to_derived_irreducible_kpoint_ratio": (
            float(copied["irreducible_kpoints"]) / float(derived["irreducible_kpoints"])
        ),
        "target_details": {
            task_id: {
                "kgrid": rows[task_id]["kgrid"],
                "max_periodic_reciprocal_spacing_Ainv": rows[task_id][
                    "max_periodic_reciprocal_spacing_Ainv"
                ],
                "energy_error_meV_per_atom": _energy_error_mev(rows[task_id], reference),
                "qe_wall_seconds": rows[task_id].get("qe_wall_seconds"),
                "irreducible_kpoints": rows[task_id].get("irreducible_kpoints"),
            }
            for task_id in (
                "tio2_conventional_copied",
                "tio2_conventional_derived",
                "tio2_conventional_reference",
            )
        },
    }


def main() -> int:
    payload, rows = _load()
    energy_cutoff = _scan(
        scan_id="tio2_cutoff_energy",
        objective="total_energy",
        task_ids=[f"tio2_primitive_ecut_{scale}" for scale in ("0.50", "0.67", "0.80", "1.00", "1.20")],
        rows=rows,
        parameter=lambda row: float(row["ecutwfc_Ry"]),
        reference_task_id="tio2_primitive_ecut_1.20",
        error=_energy_error_mev,
        tolerance=ENERGY_TOLERANCE_MEV_PER_ATOM,
        error_unit="meV/atom",
    )
    kgrid = _scan(
        scan_id="tio2_kgrid_energy",
        objective="total_energy",
        task_ids=[
            "tio2_primitive_k4",
            "tio2_primitive_k6",
            "tio2_primitive_k8",
            "tio2_primitive_ecut_1.20",
            "tio2_primitive_k12",
        ],
        rows=rows,
        parameter=lambda row: float(row["kgrid"][0]),
        reference_task_id="tio2_primitive_k12",
        error=_energy_error_mev,
        tolerance=ENERGY_TOLERANCE_MEV_PER_ATOM,
        error_unit="meV/atom",
    )
    force_cutoff = _scan(
        scan_id="tio2_cutoff_force",
        objective="forces",
        task_ids=[f"tio2_force_ecut_{scale}" for scale in ("0.50", "0.80", "1.00", "1.20")],
        rows=rows,
        parameter=lambda row: float(row["ecutwfc_Ry"]),
        reference_task_id="tio2_force_ecut_1.20",
        error=_max_force_difference,
        tolerance=FORCE_TOLERANCE_EV_PER_A,
        error_unit="eV/angstrom",
    )
    scans = [energy_cutoff, kgrid, force_cutoff]
    low_energy = next(
        row for row in energy_cutoff["rows"] if row["task_id"] == "tio2_primitive_ecut_0.50"
    )
    low_force = next(
        row for row in force_cutoff["rows"] if row["task_id"] == "tio2_force_ecut_0.50"
    )
    analysis = {
        "study_id": payload.get("study_id"),
        "suite": "tio2_extension",
        "qe_version": payload.get("qe_version"),
        "case_count": len(rows),
        "all_cases_successful": all(row.get("success") for row in rows.values()),
        "thresholds": {
            "energy_meV_per_atom": ENERGY_TOLERANCE_MEV_PER_ATOM,
            "force_eV_per_A": FORCE_TOLERANCE_EV_PER_A,
        },
        "scans": scans,
        "representation_transfer": _representation(rows),
        "objective_specific_contrast": {
            "shared_cutoff_pair_Ry": [37.5, 300.0],
            "energy_error_meV_per_atom": low_energy["error"],
            "energy_passes_1_meV_per_atom": low_energy["passes_tolerance"],
            "force_error_eV_per_A": low_force["error"],
            "force_passes_0p01_eV_per_A": low_force["passes_tolerance"],
            "interpretation": (
                "The same cutoff pair has different objective-specific outcomes; "
                "SCF completion or evidence for one property is not substituted for the other."
            ),
        },
        "initialization_replays": [_initialization_replay(scan) for scan in scans],
        "scope_note": (
            "Anatase TiO2 is a material-level stress case. These observations validate "
            "the tested settings and policy behavior, not a universal transferable cutoff."
        ),
    }
    OUTPUT_PATH.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT_PATH)
    for scan in scans:
        print(scan["scan_id"], scan["minimum_sustained_task_id"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
