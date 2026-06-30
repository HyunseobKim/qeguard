import argparse
import json
import math
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ase import Atoms
from ase.build import bulk

from qe_guarded_reuse.parsing import build_summary
from qe_guarded_reuse.retrieval.knowledge_store import (
    SqliteQeKnowledgeStore,
    _token_overlap_score,
)

DEFAULT_MODES: Tuple[str, ...] = (
    "formula_only",
    "formula_volume",
    "local_descriptor",
    "structure_only_core",
    "full_structure_aware",
)
ALL_MODES: Tuple[str, ...] = (
    *DEFAULT_MODES,
    "structure_only_core_custom",
    "spacegroup_only",
    "symmetry_only",
    "local_symmetry",
    "local_fingerprint",
    "local_symmetry_fingerprint",
    "full_minus_fingerprint",
    "full_minus_symmetry",
    "full_minus_calc_result",
)
STRUCTURE_ONLY_CORE_GROUP_NAMES: Tuple[str, ...] = (
    "formula",
    "volume",
    "local_env",
    "fingerprint",
    "symmetry",
)
STRUCTURE_ONLY_CORE_CUSTOM_SCALES: Dict[str, float] = {
    group: 1.0 for group in STRUCTURE_ONLY_CORE_GROUP_NAMES
}
STRUCTURE_ONLY_CORE_CUSTOM_LABEL = "custom"


def _float_or_none(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_or_none(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_kgrid(value: Any) -> Optional[List[int]]:
    if not isinstance(value, list) or len(value) != 3:
        return None
    out: List[int] = []
    for item in value:
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            return None
    return out


def _relative_diff(left: Optional[float], right: Optional[float]) -> float:
    if left is None or right is None:
        return 1.0
    denom = max(abs(left), 1.0e-9)
    return min(abs(left - right) / denom, 1.0)


def _kgrid_distance(left: Optional[List[int]], right: Optional[List[int]]) -> float:
    if not isinstance(left, list) or not isinstance(right, list):
        return 1.0
    if len(left) != 3 or len(right) != 3:
        return 1.0
    diff = abs(left[0] - right[0]) + abs(left[1] - right[1]) + abs(left[2] - right[2])
    scale = max(sum(abs(item) for item in left), 1)
    return min(diff / scale, 1.0)


def _fingerprint_distance(left: Any, right: Any) -> float:
    if not isinstance(left, list) or not isinstance(right, list):
        return 1.0
    dim = min(len(left), len(right))
    if dim <= 0:
        return 1.0
    diffs: List[float] = []
    for idx in range(dim):
        lval = _float_or_none(left[idx])
        rval = _float_or_none(right[idx])
        if lval is None or rval is None:
            continue
        denom = max(abs(lval), abs(rval), 1.0)
        diffs.append(min(abs(lval - rval) / denom, 1.0))
    if not diffs:
        return 1.0
    return min(sum(diffs) / len(diffs), 1.0)


def _extract_case_formula(case: Dict[str, Any]) -> Optional[str]:
    if not isinstance(case, dict):
        return None
    explicit = str(case.get("formula") or "").strip()
    if explicit:
        return explicit
    summary = case.get("summary")
    if not isinstance(summary, dict):
        return None
    structure = summary.get("structure")
    if not isinstance(structure, dict):
        return None
    descriptors = structure.get("descriptors")
    if isinstance(descriptors, dict):
        reduced = str(descriptors.get("reduced_formula") or "").strip()
        if reduced:
            return reduced
    positions = structure.get("atomic_positions")
    if not isinstance(positions, list):
        return None
    counts: Dict[str, int] = {}
    for atom in positions:
        if not isinstance(atom, dict):
            continue
        label = str(atom.get("label") or "").strip()
        if not label:
            continue
        counts[label] = int(counts.get(label, 0)) + 1
    if not counts:
        return None
    return "".join(
        f"{label}{count if count > 1 else ''}"
        for label, count in sorted(counts.items(), key=lambda item: item[0])
    )


def _extract_case_family(case: Dict[str, Any]) -> str:
    metadata = case.get("metadata")
    if isinstance(metadata, dict):
        family = str(metadata.get("family") or "").strip()
        if family:
            return family
    formula = _extract_case_formula(case)
    if formula:
        return formula
    match_group = str(case.get("match_group") or "").strip()
    if "::" in match_group:
        return match_group.split("::", 1)[0]
    return match_group or "unknown"


def _parse_csv_tokens(raw: Optional[str]) -> List[str]:
    return [token.strip() for token in str(raw or "").split(",") if token.strip()]


def _normalize_family_filter(values: Sequence[str]) -> Optional[set[str]]:
    normalized = {str(value).strip().lower() for value in values if str(value).strip()}
    return normalized or None


def _family_selected(
    family: str,
    include_families: Optional[set[str]],
    exclude_families: Optional[set[str]],
) -> bool:
    normalized = str(family or "").strip().lower()
    if include_families is not None and normalized not in include_families:
        return False
    if exclude_families is not None and normalized in exclude_families:
        return False
    return True


def _list_query_families(
    records: Dict[str, Dict[str, Any]],
    *,
    include_families: Optional[set[str]] = None,
    exclude_families: Optional[set[str]] = None,
) -> List[str]:
    families = {
        str(record.get("family") or "").strip()
        for record in records.values()
        if bool(record.get("query"))
        and _family_selected(
            str(record.get("family") or ""),
            include_families,
            exclude_families,
        )
    }
    return sorted(family for family in families if family)


def _build_family_holdout_folds(families: Sequence[str], fold_count: int) -> List[List[str]]:
    safe_fold_count = max(2, int(fold_count))
    available = [str(family).strip() for family in families if str(family).strip()]
    if len(available) < safe_fold_count:
        raise ValueError(
            f"family holdout folds ({safe_fold_count}) cannot exceed available query families ({len(available)})."
        )
    folds: List[List[str]] = [[] for _ in range(safe_fold_count)]
    for index, family in enumerate(sorted(available)):
        folds[index % safe_fold_count].append(family)
    return folds


def _aggregate_holdout_fold_metrics(folds: Sequence[Dict[str, Any]], modes: Sequence[str]) -> Dict[str, Any]:
    aggregated: Dict[str, Any] = {}
    for mode in modes:
        mode_folds = [
            fold.get("metrics", {}).get(mode)
            for fold in folds
            if isinstance(fold.get("metrics"), dict) and isinstance(fold.get("metrics", {}).get(mode), dict)
        ]
        if not mode_folds:
            aggregated[mode] = {}
            continue

        query_weight = sum(int(metrics.get("query_count") or 0) for metrics in mode_folds)
        same_formula_weight = sum(int(metrics.get("same_formula_query_count") or 0) for metrics in mode_folds)
        hit_names = sorted(
            {
                str(name)
                for metrics in mode_folds
                for name in ((metrics.get("hits") or {}).keys())
            }
        )
        ndcg_names = sorted(
            {
                str(name)
                for metrics in mode_folds
                for name in ((metrics.get("ndcg") or {}).keys())
            }
        )
        aggregated[mode] = {
            "query_count": int(query_weight),
            "same_formula_query_count": int(same_formula_weight),
            "top1_accuracy": round(
                (
                    sum(
                        float(metrics.get("top1_accuracy") or 0.0)
                        * float(metrics.get("query_count") or 0)
                        for metrics in mode_folds
                    )
                    / float(query_weight)
                )
                if query_weight
                else 0.0,
                6,
            ),
            "mrr": round(
                (
                    sum(
                        float(metrics.get("mrr") or 0.0)
                        * float(metrics.get("query_count") or 0)
                        for metrics in mode_folds
                    )
                    / float(query_weight)
                )
                if query_weight
                else 0.0,
                6,
            ),
            "same_polymorph_accuracy": round(
                (
                    sum(
                        float(metrics.get("same_polymorph_accuracy") or 0.0)
                        * float(metrics.get("same_formula_query_count") or 0)
                        for metrics in mode_folds
                    )
                    / float(same_formula_weight)
                )
                if same_formula_weight
                else 0.0,
                6,
            ),
            "hard_negative_fp_rate": round(
                (
                    sum(
                        float(metrics.get("hard_negative_fp_rate") or 0.0)
                        * float(metrics.get("same_formula_query_count") or 0)
                        for metrics in mode_folds
                    )
                    / float(same_formula_weight)
                )
                if same_formula_weight
                else 0.0,
                6,
            ),
            "hits": {
                name: round(
                    (
                        sum(
                            float(((metrics.get("hits") or {}).get(name)) or 0.0)
                            * float(metrics.get("query_count") or 0)
                            for metrics in mode_folds
                        )
                        / float(query_weight)
                    )
                    if query_weight
                    else 0.0,
                    6,
                )
                for name in hit_names
            },
            "ndcg": {
                name: round(
                    (
                        sum(
                            float(((metrics.get("ndcg") or {}).get(name)) or 0.0)
                            * float(metrics.get("query_count") or 0)
                            for metrics in mode_folds
                        )
                        / float(query_weight)
                    )
                    if query_weight
                    else 0.0,
                    6,
                )
                for name in ndcg_names
            },
        }
    return aggregated


def _evaluate_family_holdout(
    modes: Sequence[str],
    records: Dict[str, Dict[str, Any]],
    top_k_values: Sequence[int],
    *,
    include_families: Optional[set[str]] = None,
    exclude_families: Optional[set[str]] = None,
    fold_count: int,
) -> Dict[str, Any]:
    families = _list_query_families(
        records,
        include_families=include_families,
        exclude_families=exclude_families,
    )
    folds = _build_family_holdout_folds(families, fold_count)
    fold_results: List[Dict[str, Any]] = []
    for index, fold_families in enumerate(folds, start=1):
        selected = {family.lower() for family in fold_families}
        fold_metrics = {
            mode: _evaluate_mode(
                mode,
                records,
                top_k_values,
                include_families=selected,
                exclude_families=None,
            )
            for mode in modes
        }
        fold_results.append(
            {
                "fold_index": index,
                "test_families": list(fold_families),
                "metrics": fold_metrics,
            }
        )
    return {
        "family_count": len(families),
        "fold_count": len(folds),
        "families": families,
        "folds": fold_results,
        "weighted_average": _aggregate_holdout_fold_metrics(fold_results, modes),
    }


def _dcg(relevances: Iterable[int], k: int) -> float:
    total = 0.0
    for index, relevance in enumerate(list(relevances)[:k], start=1):
        if relevance <= 0:
            continue
        total += float(relevance) / math.log2(index + 1.0)
    return total


def _ndcg_at_k(ranked_ids: Sequence[str], positives: Sequence[str], k: int) -> float:
    safe_k = max(1, int(k))
    positive_set = {str(item) for item in positives if str(item).strip()}
    if not positive_set:
        return 0.0
    actual = [1 if ranked_id in positive_set else 0 for ranked_id in ranked_ids[:safe_k]]
    ideal = [1] * min(len(positive_set), safe_k)
    ideal_dcg = _dcg(ideal, safe_k)
    if ideal_dcg <= 0:
        return 0.0
    return min(_dcg(actual, safe_k) / ideal_dcg, 1.0)


def _same_formula_hard_negative_ids(
    base: Dict[str, Any],
    records: Dict[str, Dict[str, Any]],
    positive_ids: Sequence[str],
) -> List[str]:
    base_formula = str(((base.get("structure") or {}).get("formula")) or "").strip()
    base_group = str(base.get("match_group") or "").strip()
    positive_set = {str(item) for item in positive_ids}
    out: List[str] = []
    if not base_formula:
        return out
    for candidate_id, record in records.items():
        if candidate_id in positive_set:
            continue
        if str(record.get("match_group") or "").strip() == base_group:
            continue
        candidate_formula = str(((record.get("structure") or {}).get("formula")) or "").strip()
        if candidate_formula and candidate_formula == base_formula:
            out.append(candidate_id)
    return out


def _highest_ranked_in_set(ranked_ids: Sequence[str], candidate_ids: Sequence[str]) -> Optional[str]:
    candidates = {str(item) for item in candidate_ids if str(item).strip()}
    if not candidates:
        return None
    for ranked_id in ranked_ids:
        if ranked_id in candidates:
            return ranked_id
    return None


def _bucket_retrieval_case(
    *,
    rank_of_first_positive: Optional[int],
    top_candidates: Sequence[Dict[str, Any]],
    same_formula_hard_negatives: Sequence[str],
) -> str:
    if rank_of_first_positive == 1:
        return "success_top1"
    top1 = top_candidates[0] if top_candidates else {}
    top1_is_hard_negative = bool(top1.get("is_same_formula_hard_negative"))
    if top1_is_hard_negative:
        return "same_formula_hard_negative_top1"
    if rank_of_first_positive is None:
        return "positive_not_found"
    if rank_of_first_positive <= 5:
        return "positive_in_top5_but_not_top1"
    return "positive_below_top5"


def _summarize_error_buckets(case_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    failures: List[Dict[str, Any]] = []
    for case in case_results:
        bucket = str(case.get("error_bucket") or "unknown")
        counts[bucket] = int(counts.get(bucket, 0)) + 1
        if bucket != "success_top1":
            failures.append(case)
    total = len(case_results)
    return {
        "counts": {name: int(count) for name, count in sorted(counts.items(), key=lambda item: item[0])},
        "rates": {
            name: round((float(count) / float(total)) if total else 0.0, 6)
            for name, count in sorted(counts.items(), key=lambda item: item[0])
        },
        "failure_examples": [
            {
                "case_id": str(case.get("case_id") or ""),
                "family": str(case.get("family") or ""),
                "match_group": str(case.get("match_group") or ""),
                "error_bucket": str(case.get("error_bucket") or ""),
                "first_positive_rank": case.get("first_positive_rank"),
                "top_candidates": case.get("top_candidates") or [],
            }
            for case in sorted(
                failures,
                key=lambda item: (
                    str(item.get("error_bucket") or ""),
                    int(item.get("first_positive_rank") or 10**9),
                    str(item.get("case_id") or ""),
                ),
            )[:15]
        ],
    }


def _summarize_family_difficulty(family_metrics: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    ranked = sorted(
        (
            {
                "family": family,
                "query_count": int(metrics.get("query_count") or 0),
                "top1_accuracy": float(metrics.get("top1_accuracy") or 0.0),
                "mrr": float(metrics.get("mrr") or 0.0),
                "same_polymorph_accuracy": float(metrics.get("same_polymorph_accuracy") or 0.0),
                "hard_negative_fp_rate": float(metrics.get("hard_negative_fp_rate") or 0.0),
            }
            for family, metrics in family_metrics.items()
            if int(metrics.get("query_count") or 0) > 0
        ),
        key=lambda item: (
            item["top1_accuracy"],
            item["same_polymorph_accuracy"],
            -item["hard_negative_fp_rate"],
            item["mrr"],
            item["family"],
        ),
    )
    return ranked[:10]


def _infer_benchmark_case_id(record: Dict[str, Any]) -> str:
    explicit = str(record.get("benchmark_case_id") or "").strip()
    if explicit:
        return explicit
    run_id = str(record.get("run_id") or "").strip()
    if run_id.startswith("bench-") and len(run_id) > len("bench-"):
        return run_id[len("bench-") :]
    return ""


def _atoms_to_structure_payload(atoms: Atoms) -> Dict[str, Any]:
    return {
        "alat_bohr": None,
        "cell_vectors": atoms.cell.array.tolist(),
        "atomic_positions": [
            {"label": str(atom.symbol), "position": [float(x) for x in atom.position]}
            for atom in atoms
        ],
    }


def _make_summary(
    atoms: Atoms,
    *,
    kgrid: Sequence[int],
    ecutwfc_ry: float,
    ecutrho_ry: float,
    xc_functional: str,
    smearing: str,
    degauss_ry: float,
    converged: bool,
    iterations: int,
    total_energy_ry: float,
    fermi_energy_ev: float,
    band_gap_ev: float,
) -> Dict[str, Any]:
    occupied = [[1.0, 0.0]]
    eigenvalues = [[fermi_energy_ev - max(band_gap_ev, 0.0) - 0.5, fermi_energy_ev + max(band_gap_ev, 0.0) + 0.5]]
    if band_gap_ev <= 1.0e-6:
        occupied = [[1.0, 0.0]]
        eigenvalues = [[fermi_energy_ev - 0.05, fermi_energy_ev + 0.00001]]
    return build_summary(
        stdout_data={
            "calculation_type": "scf",
            "xc_functional": xc_functional,
            "ecutwfc_ry": ecutwfc_ry,
            "ecutrho_ry": ecutrho_ry,
            "kgrid": list(kgrid),
            "smearing_type": smearing,
            "degauss_ry": degauss_ry,
            "converged": converged,
            "scf_iterations": iterations,
            "total_energy_ry": total_energy_ry,
            "fermi_energy_ev": fermi_energy_ev,
        },
        xml_data={
            **_atoms_to_structure_payload(atoms),
            "converged": converged,
            "scf_iterations": iterations,
            "total_energy_ry": total_energy_ry,
            "fermi_energy_ev": fermi_energy_ev,
            "eigenvalues_ev": eigenvalues,
            "occupations": occupied,
        },
    )


def _permute_axes(atoms: Atoms, order: Tuple[int, int, int]) -> Atoms:
    transformed = atoms.copy()
    cell = transformed.cell.array[list(order), :]
    scaled = transformed.get_scaled_positions(wrap=True)[:, list(order)]
    transformed.set_cell(cell, scale_atoms=False)
    transformed.set_scaled_positions(scaled)
    reversed_indices = list(range(len(transformed) - 1, -1, -1))
    transformed = transformed[reversed_indices]
    transformed.pbc = True
    return transformed


def _strained(atoms: Atoms, diagonal: Tuple[float, float, float]) -> Atoms:
    transformed = atoms.copy()
    scale_matrix = [
        [float(diagonal[0]), 0.0, 0.0],
        [0.0, float(diagonal[1]), 0.0],
        [0.0, 0.0, float(diagonal[2])],
    ]
    new_cell = transformed.cell.array @ scale_matrix
    transformed.set_cell(new_cell, scale_atoms=True)
    transformed.pbc = True
    return transformed


def _build_case_specs() -> List[Dict[str, Any]]:
    si_diamond = bulk("Si", "diamond", a=5.43)
    si_fcc = bulk("Si", "fcc", a=4.10)
    ge_diamond = bulk("Ge", "diamond", a=5.66)
    si_bcc = bulk("Si", "bcc", a=3.20)
    c_diamond = bulk("C", "diamond", a=3.57)

    return [
        {
            "id": "si_diamond_ref",
            "match_group": "si_diamond",
            "query": True,
            "atoms": si_diamond,
            "kgrid": [8, 8, 8],
            "ecutwfc_ry": 30.0,
            "ecutrho_ry": 240.0,
            "total_energy_ry": -89.28,
            "fermi_energy_ev": 5.9,
            "band_gap_ev": 0.6,
        },
        {
            "id": "si_diamond_strained",
            "match_group": "si_diamond",
            "query": True,
            "atoms": _strained(si_diamond, (1.02, 0.99, 1.01)),
            "kgrid": [8, 8, 8],
            "ecutwfc_ry": 32.0,
            "ecutrho_ry": 256.0,
            "total_energy_ry": -89.24,
            "fermi_energy_ev": 5.9,
            "band_gap_ev": 0.55,
        },
        {
            "id": "si_diamond_permuted",
            "match_group": "si_diamond",
            "query": True,
            "atoms": _permute_axes(si_diamond, (1, 2, 0)),
            "kgrid": [6, 6, 6],
            "ecutwfc_ry": 28.0,
            "ecutrho_ry": 224.0,
            "total_energy_ry": -89.27,
            "fermi_energy_ev": 5.9,
            "band_gap_ev": 0.58,
        },
        {
            "id": "si_fcc_ref",
            "match_group": "si_fcc",
            "query": True,
            "atoms": si_fcc,
            "kgrid": [10, 10, 10],
            "ecutwfc_ry": 30.0,
            "ecutrho_ry": 240.0,
            "total_energy_ry": -87.10,
            "fermi_energy_ev": 6.2,
            "band_gap_ev": 0.0,
        },
        {
            "id": "si_fcc_strained",
            "match_group": "si_fcc",
            "query": True,
            "atoms": _strained(si_fcc, (1.01, 1.00, 0.98)),
            "kgrid": [10, 10, 8],
            "ecutwfc_ry": 32.0,
            "ecutrho_ry": 256.0,
            "total_energy_ry": -87.05,
            "fermi_energy_ev": 6.2,
            "band_gap_ev": 0.0,
        },
        {
            "id": "si_fcc_permuted",
            "match_group": "si_fcc",
            "query": True,
            "atoms": _permute_axes(si_fcc, (2, 0, 1)),
            "kgrid": [8, 8, 8],
            "ecutwfc_ry": 28.0,
            "ecutrho_ry": 224.0,
            "total_energy_ry": -87.08,
            "fermi_energy_ev": 6.2,
            "band_gap_ev": 0.0,
        },
        {
            "id": "ge_diamond_ref",
            "match_group": "ge_diamond",
            "query": True,
            "atoms": ge_diamond,
            "kgrid": [8, 8, 8],
            "ecutwfc_ry": 28.0,
            "ecutrho_ry": 224.0,
            "total_energy_ry": -65.40,
            "fermi_energy_ev": 4.9,
            "band_gap_ev": 0.1,
        },
        {
            "id": "ge_diamond_strained",
            "match_group": "ge_diamond",
            "query": True,
            "atoms": _strained(ge_diamond, (0.99, 1.02, 1.01)),
            "kgrid": [8, 8, 6],
            "ecutwfc_ry": 30.0,
            "ecutrho_ry": 240.0,
            "total_energy_ry": -65.35,
            "fermi_energy_ev": 4.9,
            "band_gap_ev": 0.08,
        },
        {
            "id": "ge_diamond_permuted",
            "match_group": "ge_diamond",
            "query": True,
            "atoms": _permute_axes(ge_diamond, (1, 0, 2)),
            "kgrid": [6, 6, 6],
            "ecutwfc_ry": 26.0,
            "ecutrho_ry": 208.0,
            "total_energy_ry": -65.37,
            "fermi_energy_ev": 4.9,
            "band_gap_ev": 0.09,
        },
        {
            "id": "si_bcc_ref",
            "match_group": "si_bcc",
            "query": False,
            "atoms": si_bcc,
            "kgrid": [10, 10, 10],
            "ecutwfc_ry": 30.0,
            "ecutrho_ry": 240.0,
            "total_energy_ry": -86.70,
            "fermi_energy_ev": 6.1,
            "band_gap_ev": 0.0,
        },
        {
            "id": "c_diamond_ref",
            "match_group": "c_diamond",
            "query": False,
            "atoms": c_diamond,
            "kgrid": [8, 8, 8],
            "ecutwfc_ry": 40.0,
            "ecutrho_ry": 320.0,
            "total_energy_ry": -22.10,
            "fermi_energy_ev": 7.5,
            "band_gap_ev": 4.5,
        },
    ]


def _build_case_summaries(case_specs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for spec in case_specs:
        atoms = spec["atoms"]
        summary = _make_summary(
            atoms,
            kgrid=spec["kgrid"],
            ecutwfc_ry=float(spec["ecutwfc_ry"]),
            ecutrho_ry=float(spec["ecutrho_ry"]),
            xc_functional="PBE",
            smearing="gaussian",
            degauss_ry=0.01,
            converged=True,
            iterations=6,
            total_energy_ry=float(spec["total_energy_ry"]),
            fermi_energy_ev=float(spec["fermi_energy_ev"]),
            band_gap_ev=float(spec["band_gap_ev"]),
        )
        cases.append(
            {
                "id": str(spec["id"]),
                "formula": _extract_case_formula({"summary": summary}),
                "match_group": str(spec["match_group"]),
                "query": bool(spec.get("query", True)),
                "metadata": {"family": str(spec["match_group"]).split("_", 1)[0]},
                "summary": summary,
            }
        )
    return cases


def _build_templated_llm_summary(case: Dict[str, Any]) -> Dict[str, Any]:
    summary = case.get("summary") if isinstance(case.get("summary"), dict) else {}
    structure = summary.get("structure") if isinstance(summary.get("structure"), dict) else {}
    descriptors = (
        structure.get("descriptors") if isinstance(structure.get("descriptors"), dict) else {}
    )
    calculation = summary.get("calculation") if isinstance(summary.get("calculation"), dict) else {}
    scf_result = summary.get("scf_result") if isinstance(summary.get("scf_result"), dict) else {}
    electronic = (
        summary.get("electronic_structure")
        if isinstance(summary.get("electronic_structure"), dict)
        else {}
    )
    formula = str(case.get("formula") or structure.get("source_formula") or "unknown").strip()
    crystal_system = str(descriptors.get("crystal_system") or "unknown").strip()
    spacegroup = str(descriptors.get("spacegroup_symbol") or "unknown").strip()
    reduced_formula = str(descriptors.get("reduced_formula") or formula or "unknown").strip()
    primitive_volume = _float_or_none(descriptors.get("primitive_volume_per_atom_bohr3"))
    nn_distance = _float_or_none(descriptors.get("nn_distance_median_bohr"))
    coordination = _float_or_none(descriptors.get("coordination_proxy_median"))
    band_gap = _float_or_none(electronic.get("band_gap_eV"))
    gap_text = "metal-like"
    if band_gap is not None:
        if band_gap <= 1.0e-6:
            gap_text = "metal-like"
        elif band_gap < 0.5:
            gap_text = "small-gap"
        elif band_gap < 2.5:
            gap_text = "semiconducting"
        else:
            gap_text = "wide-gap"
    kgrid = calculation.get("kgrid")
    return {
        "overview": (
            f"structure_profile formula={formula} reduced_formula={reduced_formula} "
            f"crystal_system={crystal_system} spacegroup={spacegroup}"
        ),
        "key_points": [
            f"structure_formula={formula}",
            f"structure_reduced_formula={reduced_formula}",
            f"structure_crystal_system={crystal_system}",
            f"structure_spacegroup={spacegroup}",
            f"structure_primitive_volume_per_atom={primitive_volume}",
            f"structure_nn_distance_median_bohr={nn_distance}",
            f"structure_coordination_proxy_median={coordination}",
        ],
        "quality_checks": [
            f"converged={scf_result.get('converged')}",
            f"kgrid={kgrid}",
            f"band_gap_eV={band_gap}",
            f"electronic_character={gap_text}",
        ],
        "next_actions": [
            f"compare similar_structure cases for formula={formula}",
            f"review electronic and calculation settings for formula={formula}",
        ],
    }


def _load_cases_from_json(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("cases JSON must be a list.")
    cases: List[Dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        summary = item.get("summary")
        if not isinstance(summary, dict):
            raise ValueError("each case must include a summary dict.")
        cases.append(
            {
                "id": str(item.get("id") or ""),
                "formula": _extract_case_formula(item),
                "match_group": str(item.get("match_group") or ""),
                "query": bool(item.get("query", True)),
                "metadata": item.get("metadata") if isinstance(item.get("metadata"), dict) else {},
                "source": item.get("source") if isinstance(item.get("source"), dict) else {},
                "llm_summary": item.get("llm_summary"),
                "query_text_templates": (
                    item.get("query_text_templates")
                    if isinstance(item.get("query_text_templates"), list)
                    else []
                ),
                "summary": summary,
            }
        )
    return cases


def _load_queries_from_json(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("queries JSON must be a list.")
    queries: List[Dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        case_id = str(item.get("case_id") or item.get("query_case_id") or "").strip()
        query_text = str(item.get("query_text") or "").strip()
        if not case_id or not query_text:
            continue
        queries.append(
            {
                "id": str(item.get("id") or f"{case_id}:{len(queries) + 1}"),
                "case_id": case_id,
                "query_text": query_text,
                "query_type": str(item.get("query_type") or "generic").strip() or "generic",
                "filters": item.get("filters") if isinstance(item.get("filters"), dict) else {},
                "expected_positive_ids": [
                    str(value)
                    for value in (item.get("expected_positive_ids") or [])
                    if str(value).strip()
                ],
            }
        )
    return queries


def _ensure_unique_case_ids(cases: Sequence[Dict[str, Any]], *, label: str) -> None:
    seen: set[str] = set()
    duplicates: List[str] = []
    for case in cases:
        case_id = str(case.get("id") or "").strip()
        if not case_id:
            continue
        if case_id in seen:
            duplicates.append(case_id)
            continue
        seen.add(case_id)
    if duplicates:
        duplicate_preview = ", ".join(sorted(set(duplicates))[:10])
        raise ValueError(f"{label} has duplicate case ids: {duplicate_preview}")


def _assert_disjoint_case_ids(
    left_cases: Sequence[Dict[str, Any]],
    right_cases: Sequence[Dict[str, Any]],
    *,
    left_label: str,
    right_label: str,
) -> None:
    left_ids = {str(case.get("id") or "").strip() for case in left_cases if str(case.get("id") or "").strip()}
    right_ids = {str(case.get("id") or "").strip() for case in right_cases if str(case.get("id") or "").strip()}
    overlap = sorted(left_ids.intersection(right_ids))
    if overlap:
        overlap_preview = ", ".join(overlap[:10])
        raise ValueError(
            f"{left_label} and {right_label} have overlapping case ids: {overlap_preview}"
        )


def _prepare_records(
    store: SqliteQeKnowledgeStore,
    cases: Sequence[Dict[str, Any]],
    *,
    llm_summary_mode: str = "case",
) -> Dict[str, Dict[str, Any]]:
    records: Dict[str, Dict[str, Any]] = {}
    for case in cases:
        case_id = str(case["id"])
        llm_summary = None
        if llm_summary_mode == "case":
            llm_summary = case.get("llm_summary")
        elif llm_summary_mode == "templated":
            llm_summary = case.get("llm_summary") or _build_templated_llm_summary(case)
        elif llm_summary_mode == "off":
            llm_summary = None
        else:
            raise ValueError(f"unsupported llm summary mode: {llm_summary_mode}")
        record = store.upsert_run(
            run_id=f"bench-{case_id}",
            node_id="1",
            session_id="bench-session",
            username="benchmark",
            summary=case["summary"],
            llm_summary=llm_summary,
            summary_metadata={"source": "synthetic-benchmark"},
            parser_warnings=[],
            band_gap_reliability={
                "occupation_source": "occupations",
                "used_fermi_fallback": False,
                "reliability": "high",
            },
        )
        record["benchmark_case_id"] = case_id
        record["match_group"] = str(case["match_group"])
        record["query"] = bool(case.get("query", True))
        record["family"] = _extract_case_family(case)
        record["source"] = case.get("source") if isinstance(case.get("source"), dict) else {}
        record["query_text_templates"] = (
            case.get("query_text_templates")
            if isinstance(case.get("query_text_templates"), list)
            else []
        )
        records[case_id] = record
    return records


def _record_matches_search_filters(record: Dict[str, Any], filters: Dict[str, Any]) -> bool:
    payload = filters if isinstance(filters, dict) else {}
    structure = record.get("structure") if isinstance(record.get("structure"), dict) else {}
    calculation = record.get("calculation") if isinstance(record.get("calculation"), dict) else {}
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    quality = record.get("quality") if isinstance(record.get("quality"), dict) else {}

    formula = str(payload.get("formula") or "").strip()
    if formula and str(structure.get("formula") or "").strip() != formula:
        return False

    xc_functional = str(payload.get("xc_functional") or "").strip()
    if xc_functional and str(calculation.get("xc_functional") or "").strip() != xc_functional:
        return False

    if payload.get("converged") is not None:
        if bool(result.get("converged")) != bool(payload.get("converged")):
            return False

    if payload.get("is_metal") is not None:
        if bool(result.get("is_metal")) != bool(payload.get("is_metal")):
            return False

    reliability = str(payload.get("reliability") or "").strip()
    if reliability and str(quality.get("reliability") or "").strip() != reliability:
        return False

    band_gap = _float_or_none(result.get("band_gap_eV"))
    min_gap = _float_or_none(payload.get("min_band_gap_ev"))
    max_gap = _float_or_none(payload.get("max_band_gap_ev"))
    if min_gap is not None and (band_gap is None or band_gap < min_gap):
        return False
    if max_gap is not None and (band_gap is None or band_gap > max_gap):
        return False
    return True


def _rank_search_records_exhaustive(
    search_records: Dict[str, Dict[str, Any]],
    *,
    query_text: str,
    filters: Dict[str, Any],
    candidate_limit: int,
    limit: int,
) -> List[Dict[str, Any]]:
    payload = filters if isinstance(filters, dict) else {}
    filtered_records = [
        record
        for record in search_records.values()
        if _record_matches_search_filters(record, payload)
    ]
    if not filtered_records:
        return []

    filtered_records.sort(
        key=lambda item: (
            str(item.get("updated_at") or ""),
            str(item.get("record_id") or ""),
        ),
        reverse=True,
    )
    safe_candidate_limit = max(1, int(candidate_limit or 120))
    candidate_records = filtered_records[:safe_candidate_limit]

    query = str(query_text or "").strip()
    if not query:
        return candidate_records[: max(1, int(limit or 20))]

    lexical_weight = _float_or_none(payload.get("lexical_weight"))
    vector_weight = _float_or_none(payload.get("vector_weight"))
    quality_weight = _float_or_none(payload.get("quality_weight"))
    recency_weight = _float_or_none(payload.get("recency_weight"))
    lw = lexical_weight if lexical_weight is not None else 0.35
    vw = vector_weight if vector_weight is not None else 0.45
    qw = quality_weight if quality_weight is not None else 0.15
    rw = recency_weight if recency_weight is not None else 0.05

    total = lw + vw + qw + rw
    if total <= 0:
        lw, vw, qw, rw = 0.35, 0.45, 0.15, 0.05
        total = 1.0
    lw /= total
    vw /= total
    qw /= total
    rw /= total

    fallback_total = lw + qw + rw
    if fallback_total > 0:
        effective_lw = lw / fallback_total
        effective_vw = 0.0
        effective_qw = qw / fallback_total
        effective_rw = rw / fallback_total
    else:
        effective_lw, effective_vw, effective_qw, effective_rw = 1.0, 0.0, 0.0, 0.0

    max_updated = max((str(item.get("updated_at") or "") for item in candidate_records), default="")
    ranked: List[Dict[str, Any]] = []
    for item in candidate_records:
        lexical_score = _token_overlap_score(query, str(item.get("search_text") or ""))
        quality_score = _float_or_none((item.get("quality") or {}).get("score")) or 0.0
        normalized_quality = max(0.0, min(quality_score / 100.0, 1.0))
        recency_score = 1.0 if str(item.get("updated_at") or "") == max_updated else 0.6
        hybrid_score = (
            effective_lw * lexical_score
            + effective_vw * 0.0
            + effective_qw * normalized_quality
            + effective_rw * recency_score
        )
        ranked_item = dict(item)
        ranked_item["search_rank"] = {
            "hybrid_score": round(hybrid_score, 6),
            "lexical_score": round(lexical_score, 6),
            "vector_score": 0.0,
            "quality_score": round(normalized_quality, 6),
            "weights": {
                "lexical": round(effective_lw, 4),
                "vector": round(effective_vw, 4),
                "quality": round(effective_qw, 4),
                "recency": round(effective_rw, 4),
            },
        }
        ranked.append(ranked_item)
    ranked.sort(
        key=lambda item: (
            float((item.get("search_rank") or {}).get("hybrid_score") or 0.0),
            str(item.get("updated_at") or ""),
            str(item.get("record_id") or ""),
        ),
        reverse=True,
    )
    return ranked[: max(1, int(limit or 20))]


def _score_formula_only(base: Dict[str, Any], candidate: Dict[str, Any]) -> float:
    base_formula = str(((base.get("structure") or {}).get("formula")) or "").strip()
    cand_formula = str(((candidate.get("structure") or {}).get("formula")) or "").strip()
    return 1.0 if base_formula and base_formula == cand_formula else 0.0


def _score_formula_volume(base: Dict[str, Any], candidate: Dict[str, Any]) -> float:
    base_structure = base.get("structure") if isinstance(base.get("structure"), dict) else {}
    cand_structure = candidate.get("structure") if isinstance(candidate.get("structure"), dict) else {}
    score = _score_formula_only(base, candidate)
    if score <= 0:
        return 0.0
    score -= 0.35 * _relative_diff(
        _float_or_none(base_structure.get("volume_per_atom")),
        _float_or_none(cand_structure.get("volume_per_atom")),
    )
    return max(0.0, min(1.0, score))


def _score_local_descriptor(base: Dict[str, Any], candidate: Dict[str, Any]) -> float:
    base_structure = base.get("structure") if isinstance(base.get("structure"), dict) else {}
    cand_structure = candidate.get("structure") if isinstance(candidate.get("structure"), dict) else {}
    base_calc = base.get("calculation") if isinstance(base.get("calculation"), dict) else {}
    cand_calc = candidate.get("calculation") if isinstance(candidate.get("calculation"), dict) else {}
    base_result = base.get("result") if isinstance(base.get("result"), dict) else {}
    cand_result = candidate.get("result") if isinstance(candidate.get("result"), dict) else {}
    base_desc = (
        base_structure.get("descriptors") if isinstance(base_structure.get("descriptors"), dict) else {}
    )
    cand_desc = (
        cand_structure.get("descriptors") if isinstance(cand_structure.get("descriptors"), dict) else {}
    )

    score = 1.0
    if _score_formula_only(base, candidate) <= 0:
        score -= 0.5
    score -= 0.25 * _relative_diff(
        _float_or_none(base_structure.get("volume_per_atom")),
        _float_or_none(cand_structure.get("volume_per_atom")),
    )
    reduced_left = str(base_desc.get("reduced_formula") or "").strip()
    reduced_right = str(cand_desc.get("reduced_formula") or "").strip()
    if reduced_left and reduced_right and reduced_left != reduced_right:
        score -= 0.15
    score -= 0.08 * _relative_diff(
        _float_or_none(base_desc.get("lattice_anisotropy")),
        _float_or_none(cand_desc.get("lattice_anisotropy")),
    )
    score -= 0.10 * _relative_diff(
        _float_or_none(base_desc.get("nn_distance_median_bohr")),
        _float_or_none(cand_desc.get("nn_distance_median_bohr")),
    )
    score -= 0.08 * _relative_diff(
        _float_or_none(base_desc.get("coordination_proxy_median")),
        _float_or_none(cand_desc.get("coordination_proxy_median")),
    )
    score -= 0.18 * _kgrid_distance(
        _coerce_kgrid(base_calc.get("kgrid")),
        _coerce_kgrid(cand_calc.get("kgrid")),
    )
    score -= 0.12 * _relative_diff(
        _float_or_none(base_calc.get("ecutwfc_Ry")),
        _float_or_none(cand_calc.get("ecutwfc_Ry")),
    )
    score -= 0.08 * _relative_diff(
        _float_or_none(base_result.get("band_gap_eV")),
        _float_or_none(cand_result.get("band_gap_eV")),
    )
    return max(0.0, min(1.0, score))


def _score_weighted_similarity(
    base: Dict[str, Any],
    candidate: Dict[str, Any],
    *,
    include_volume: bool = True,
    include_lattice: bool = True,
    include_primitive_volume: bool = True,
    include_nn_distance: bool = True,
    include_coordination: bool = True,
    include_fingerprint: bool = True,
    include_symmetry: bool = True,
    include_calc: bool = True,
    include_result: bool = True,
    include_total_energy: bool = True,
    include_xc_bonus: bool = True,
    include_quality_bonus: bool = True,
    formula_scale: float = 1.0,
    volume_scale: float = 1.0,
    local_env_scale: float = 1.0,
    fingerprint_scale: float = 1.0,
    symmetry_scale: float = 1.0,
) -> float:
    base_structure = base.get("structure") if isinstance(base.get("structure"), dict) else {}
    cand_structure = candidate.get("structure") if isinstance(candidate.get("structure"), dict) else {}
    base_calc = base.get("calculation") if isinstance(base.get("calculation"), dict) else {}
    cand_calc = candidate.get("calculation") if isinstance(candidate.get("calculation"), dict) else {}
    base_result = base.get("result") if isinstance(base.get("result"), dict) else {}
    cand_result = candidate.get("result") if isinstance(candidate.get("result"), dict) else {}
    cand_quality = candidate.get("quality") if isinstance(candidate.get("quality"), dict) else {}
    base_desc = (
        base_structure.get("descriptors") if isinstance(base_structure.get("descriptors"), dict) else {}
    )
    cand_desc = (
        cand_structure.get("descriptors") if isinstance(cand_structure.get("descriptors"), dict) else {}
    )

    score = 1.0
    if _score_formula_only(base, candidate) <= 0:
        score -= 0.5 * formula_scale

    reduced_left = str(base_desc.get("reduced_formula") or "").strip()
    reduced_right = str(cand_desc.get("reduced_formula") or "").strip()
    if reduced_left and reduced_right and reduced_left != reduced_right:
        score -= 0.15 * formula_scale

    if include_volume:
        score -= 0.25 * volume_scale * _relative_diff(
            _float_or_none(base_structure.get("volume_per_atom")),
            _float_or_none(cand_structure.get("volume_per_atom")),
        )
    if include_lattice:
        score -= 0.08 * local_env_scale * _relative_diff(
            _float_or_none(base_desc.get("lattice_anisotropy")),
            _float_or_none(cand_desc.get("lattice_anisotropy")),
        )
    if include_primitive_volume:
        score -= 0.12 * volume_scale * _relative_diff(
            _float_or_none(base_desc.get("primitive_volume_per_atom_bohr3")),
            _float_or_none(cand_desc.get("primitive_volume_per_atom_bohr3")),
        )
    if include_nn_distance:
        score -= 0.08 * local_env_scale * _relative_diff(
            _float_or_none(base_desc.get("nn_distance_median_bohr")),
            _float_or_none(cand_desc.get("nn_distance_median_bohr")),
        )
    if include_coordination:
        score -= 0.06 * local_env_scale * _relative_diff(
            _float_or_none(base_desc.get("coordination_proxy_median")),
            _float_or_none(cand_desc.get("coordination_proxy_median")),
        )
    if include_fingerprint:
        score -= 0.12 * fingerprint_scale * _fingerprint_distance(
            base_desc.get("fingerprint_v1"),
            cand_desc.get("fingerprint_v1"),
        )
    if include_calc:
        score -= 0.2 * _kgrid_distance(
            _coerce_kgrid(base_calc.get("kgrid")),
            _coerce_kgrid(cand_calc.get("kgrid")),
        )
        score -= 0.15 * _relative_diff(
            _float_or_none(base_calc.get("ecutwfc_Ry")),
            _float_or_none(cand_calc.get("ecutwfc_Ry")),
        )
    if include_result:
        score -= 0.1 * _relative_diff(
            _float_or_none(base_result.get("band_gap_eV")),
            _float_or_none(cand_result.get("band_gap_eV")),
        )
    if include_total_energy:
        score -= 0.1 * _relative_diff(
            _float_or_none(base_result.get("total_energy_Ry")),
            _float_or_none(cand_result.get("total_energy_Ry")),
        )

    if include_xc_bonus:
        if str(base_calc.get("xc_functional") or "").strip().lower() == str(
            cand_calc.get("xc_functional") or ""
        ).strip().lower():
            score += 0.1

    if include_symmetry:
        base_spacegroup = _int_or_none(base_desc.get("spacegroup_number"))
        cand_spacegroup = _int_or_none(cand_desc.get("spacegroup_number"))
        if base_spacegroup is not None and cand_spacegroup is not None:
            if base_spacegroup == cand_spacegroup:
                score += 0.08 * symmetry_scale
            else:
                score -= 0.08 * symmetry_scale

        base_crystal_system = str(base_desc.get("crystal_system") or "").strip().lower()
        cand_crystal_system = str(cand_desc.get("crystal_system") or "").strip().lower()
        if base_crystal_system and cand_crystal_system:
            if base_crystal_system == cand_crystal_system:
                score += 0.03 * symmetry_scale
            else:
                score -= 0.03 * symmetry_scale

        base_species_count = _int_or_none(base_desc.get("species_count"))
        cand_species_count = _int_or_none(cand_desc.get("species_count"))
        if base_species_count is not None and cand_species_count is not None:
            if base_species_count == cand_species_count:
                score += 0.03 * symmetry_scale
            else:
                score -= 0.03 * symmetry_scale

    if include_quality_bonus:
        if cand_result.get("converged") is True:
            score += 0.05
        reliability = str(cand_quality.get("reliability") or "").strip().lower()
        if reliability == "high":
            score += 0.05
        elif reliability == "medium":
            score += 0.02

    return max(0.0, min(1.0, score))


def _score_structure_only_core(base: Dict[str, Any], candidate: Dict[str, Any]) -> float:
    return _score_weighted_similarity(
        base,
        candidate,
        include_calc=False,
        include_result=False,
        include_total_energy=False,
        include_xc_bonus=False,
        include_quality_bonus=False,
    )


def _score_structure_only_core_custom(base: Dict[str, Any], candidate: Dict[str, Any]) -> float:
    return _score_weighted_similarity(
        base,
        candidate,
        include_calc=False,
        include_result=False,
        include_total_energy=False,
        include_xc_bonus=False,
        include_quality_bonus=False,
        formula_scale=float(STRUCTURE_ONLY_CORE_CUSTOM_SCALES.get("formula") or 1.0),
        volume_scale=float(STRUCTURE_ONLY_CORE_CUSTOM_SCALES.get("volume") or 1.0),
        local_env_scale=float(STRUCTURE_ONLY_CORE_CUSTOM_SCALES.get("local_env") or 1.0),
        fingerprint_scale=float(STRUCTURE_ONLY_CORE_CUSTOM_SCALES.get("fingerprint") or 1.0),
        symmetry_scale=float(STRUCTURE_ONLY_CORE_CUSTOM_SCALES.get("symmetry") or 1.0),
    )


def _score_spacegroup_only(base: Dict[str, Any], candidate: Dict[str, Any]) -> float:
    base_structure = base.get("structure") if isinstance(base.get("structure"), dict) else {}
    cand_structure = candidate.get("structure") if isinstance(candidate.get("structure"), dict) else {}
    base_desc = (
        base_structure.get("descriptors") if isinstance(base_structure.get("descriptors"), dict) else {}
    )
    cand_desc = (
        cand_structure.get("descriptors") if isinstance(cand_structure.get("descriptors"), dict) else {}
    )

    score = 1.0
    if _score_formula_only(base, candidate) <= 0:
        score -= 0.5

    reduced_left = str(base_desc.get("reduced_formula") or "").strip()
    reduced_right = str(cand_desc.get("reduced_formula") or "").strip()
    if reduced_left and reduced_right and reduced_left != reduced_right:
        score -= 0.15

    base_spacegroup = _int_or_none(base_desc.get("spacegroup_number"))
    cand_spacegroup = _int_or_none(cand_desc.get("spacegroup_number"))
    if base_spacegroup is not None and cand_spacegroup is not None:
        if base_spacegroup == cand_spacegroup:
            score += 0.08
        else:
            score -= 0.08

    return max(0.0, min(1.0, score))


def _score_symmetry_only(base: Dict[str, Any], candidate: Dict[str, Any]) -> float:
    return _score_weighted_similarity(
        base,
        candidate,
        include_volume=False,
        include_lattice=False,
        include_primitive_volume=False,
        include_nn_distance=False,
        include_coordination=False,
        include_fingerprint=False,
        include_calc=False,
        include_result=False,
        include_total_energy=False,
        include_xc_bonus=False,
        include_quality_bonus=False,
    )


def _score_local_symmetry(base: Dict[str, Any], candidate: Dict[str, Any]) -> float:
    return _score_weighted_similarity(
        base,
        candidate,
        include_fingerprint=False,
        include_calc=False,
        include_result=False,
        include_total_energy=False,
        include_xc_bonus=False,
        include_quality_bonus=False,
    )


def _score_local_fingerprint(base: Dict[str, Any], candidate: Dict[str, Any]) -> float:
    return _score_weighted_similarity(
        base,
        candidate,
        include_symmetry=False,
        include_calc=False,
        include_result=False,
        include_total_energy=False,
        include_xc_bonus=False,
        include_quality_bonus=False,
    )


def _score_local_symmetry_fingerprint(base: Dict[str, Any], candidate: Dict[str, Any]) -> float:
    return _score_weighted_similarity(
        base,
        candidate,
        include_calc=False,
        include_result=False,
        include_total_energy=False,
        include_xc_bonus=False,
        include_quality_bonus=False,
    )


def _score_full(base: Dict[str, Any], candidate: Dict[str, Any]) -> float:
    return _score_weighted_similarity(base, candidate)


def _score_full_minus_fingerprint(base: Dict[str, Any], candidate: Dict[str, Any]) -> float:
    return _score_weighted_similarity(base, candidate, include_fingerprint=False)


def _score_full_minus_symmetry(base: Dict[str, Any], candidate: Dict[str, Any]) -> float:
    return _score_weighted_similarity(base, candidate, include_symmetry=False)


def _score_full_minus_calc_result(base: Dict[str, Any], candidate: Dict[str, Any]) -> float:
    return _score_weighted_similarity(
        base,
        candidate,
        include_calc=False,
        include_result=False,
        include_total_energy=False,
        include_xc_bonus=False,
        include_quality_bonus=False,
    )


def _score_mode(mode: str, base: Dict[str, Any], candidate: Dict[str, Any]) -> float:
    if mode == "formula_only":
        return _score_formula_only(base, candidate)
    if mode == "formula_volume":
        return _score_formula_volume(base, candidate)
    if mode == "local_descriptor":
        return _score_local_descriptor(base, candidate)
    if mode == "structure_only_core":
        return _score_structure_only_core(base, candidate)
    if mode == "structure_only_core_custom":
        return _score_structure_only_core_custom(base, candidate)
    if mode == "spacegroup_only":
        return _score_spacegroup_only(base, candidate)
    if mode == "symmetry_only":
        return _score_symmetry_only(base, candidate)
    if mode == "local_symmetry":
        return _score_local_symmetry(base, candidate)
    if mode == "local_fingerprint":
        return _score_local_fingerprint(base, candidate)
    if mode == "local_symmetry_fingerprint":
        return _score_local_symmetry_fingerprint(base, candidate)
    if mode == "full_structure_aware":
        return _score_full(base, candidate)
    if mode == "full_minus_fingerprint":
        return _score_full_minus_fingerprint(base, candidate)
    if mode == "full_minus_symmetry":
        return _score_full_minus_symmetry(base, candidate)
    if mode == "full_minus_calc_result":
        return _score_full_minus_calc_result(base, candidate)
    raise ValueError(f"unsupported mode: {mode}")


def _rank_candidates(
    mode: str,
    base: Dict[str, Any],
    candidates: Sequence[Dict[str, Any]],
) -> List[Tuple[str, float]]:
    scored: List[Tuple[str, float]] = []
    for candidate in candidates:
        case_id = str(candidate.get("benchmark_case_id") or "")
        score = _score_mode(mode, base, candidate)
        scored.append((case_id, float(score)))
    scored.sort(key=lambda item: (item[1], item[0]), reverse=True)
    return scored


def _evaluate_mode(
    mode: str,
    records: Dict[str, Dict[str, Any]],
    top_k_values: Sequence[int],
    *,
    include_families: Optional[set[str]] = None,
    exclude_families: Optional[set[str]] = None,
) -> Dict[str, Any]:
    query_ids = [
        case_id
        for case_id, record in records.items()
        if bool(record.get("query"))
        and _family_selected(str(record.get("family") or ""), include_families, exclude_families)
    ]
    top_k_values = sorted({max(1, int(value)) for value in top_k_values})
    hit_counts = {value: 0 for value in top_k_values}
    ndcg_sums = {value: 0.0 for value in top_k_values}
    top1_count = 0
    reciprocal_rank_sum = 0.0
    same_formula_query_count = 0
    same_polymorph_count = 0
    hard_negative_fp_count = 0
    family_stats: Dict[str, Dict[str, Any]] = {}
    case_results: List[Dict[str, Any]] = []

    for case_id in query_ids:
        base = records[case_id]
        positives = {
            other_id
            for other_id, record in records.items()
            if other_id != case_id and str(record.get("match_group")) == str(base.get("match_group"))
        }
        if not positives:
            continue
        candidates = [record for other_id, record in records.items() if other_id != case_id]
        ranked = _rank_candidates(mode, base, candidates)
        ranked_ids = [item[0] for item in ranked]
        ranked_positive_ids = [ranked_id for ranked_id in ranked_ids if ranked_id in positives]
        same_formula_hard_negatives = _same_formula_hard_negative_ids(base, records, list(positives))
        same_formula_pool = list(positives) + list(same_formula_hard_negatives)
        top_same_formula_candidate = _highest_ranked_in_set(ranked_ids, same_formula_pool)
        family = str(base.get("family") or ((base.get("structure") or {}).get("formula")) or "unknown")
        family_entry = family_stats.setdefault(
            family,
            {
                "query_count": 0,
                "top1_count": 0,
                "mrr_sum": 0.0,
                "same_formula_query_count": 0,
                "same_polymorph_count": 0,
                "hard_negative_fp_count": 0,
            },
        )
        family_entry["query_count"] += 1

        rank_of_first_positive = None
        for index, ranked_id in enumerate(ranked_ids, start=1):
            if ranked_id in positives:
                rank_of_first_positive = index
                break

        if rank_of_first_positive is not None:
            reciprocal_rank_sum += 1.0 / float(rank_of_first_positive)
            family_entry["mrr_sum"] += 1.0 / float(rank_of_first_positive)
            if rank_of_first_positive == 1:
                top1_count += 1
                family_entry["top1_count"] += 1
            for top_k in top_k_values:
                if rank_of_first_positive <= top_k:
                    hit_counts[top_k] += 1
                ndcg_sums[top_k] += _ndcg_at_k(ranked_ids, list(positives), top_k)

        if same_formula_pool:
            same_formula_query_count += 1
            family_entry["same_formula_query_count"] += 1
            if top_same_formula_candidate in positives:
                same_polymorph_count += 1
                family_entry["same_polymorph_count"] += 1
            elif top_same_formula_candidate in same_formula_hard_negatives:
                hard_negative_fp_count += 1
                family_entry["hard_negative_fp_count"] += 1

        case_results.append(
            {
                "case_id": case_id,
                "family": family,
                "match_group": base.get("match_group"),
                "first_positive_rank": rank_of_first_positive,
                "same_formula_hard_negative_ids": same_formula_hard_negatives,
                "top_same_formula_candidate": top_same_formula_candidate,
                "same_formula_candidate_is_positive": top_same_formula_candidate in positives,
                "top_candidates": [
                    {
                        "case_id": ranked_id,
                        "score": round(score, 6),
                        "is_positive": ranked_id in positives,
                        "is_same_formula_hard_negative": ranked_id in same_formula_hard_negatives,
                    }
                    for ranked_id, score in ranked[:5]
                ],
            }
        )
        case_results[-1]["error_bucket"] = _bucket_retrieval_case(
            rank_of_first_positive=rank_of_first_positive,
            top_candidates=case_results[-1]["top_candidates"],
            same_formula_hard_negatives=same_formula_hard_negatives,
        )

    query_count = len(case_results)
    family_metrics = {
        family: {
            "query_count": int(stats["query_count"]),
            "top1_accuracy": round(
                (float(stats["top1_count"]) / float(stats["query_count"])) if stats["query_count"] else 0.0,
                6,
            ),
            "mrr": round(
                (float(stats["mrr_sum"]) / float(stats["query_count"])) if stats["query_count"] else 0.0,
                6,
            ),
            "same_formula_query_count": int(stats["same_formula_query_count"]),
            "same_polymorph_accuracy": round(
                (
                    float(stats["same_polymorph_count"]) / float(stats["same_formula_query_count"])
                )
                if stats["same_formula_query_count"]
                else 0.0,
                6,
            ),
            "hard_negative_fp_rate": round(
                (
                    float(stats["hard_negative_fp_count"]) / float(stats["same_formula_query_count"])
                )
                if stats["same_formula_query_count"]
                else 0.0,
                6,
            ),
        }
        for family, stats in sorted(family_stats.items(), key=lambda item: item[0])
    }
    metrics = {
        "query_count": query_count,
        "same_formula_query_count": same_formula_query_count,
        "top1_accuracy": round((top1_count / query_count) if query_count else 0.0, 6),
        "same_polymorph_accuracy": round(
            (same_polymorph_count / same_formula_query_count) if same_formula_query_count else 0.0,
            6,
        ),
        "hard_negative_fp_rate": round(
            (hard_negative_fp_count / same_formula_query_count) if same_formula_query_count else 0.0,
            6,
        ),
        "mrr": round((reciprocal_rank_sum / query_count) if query_count else 0.0, 6),
        "hits": {
            f"hit@{top_k}": round((hit_counts[top_k] / query_count) if query_count else 0.0, 6)
            for top_k in top_k_values
        },
        "ndcg": {
            f"ndcg@{top_k}": round((ndcg_sums[top_k] / query_count) if query_count else 0.0, 6)
            for top_k in top_k_values
        },
        "by_family": family_metrics,
        "worst_families": _summarize_family_difficulty(family_metrics),
        "error_buckets": _summarize_error_buckets(case_results),
        "case_results": case_results,
    }
    return metrics


def _compute_headline_metrics_from_case_results(
    case_results: Sequence[Dict[str, Any]],
    top_k_values: Sequence[int],
) -> Dict[str, Any]:
    normalized_top_k = sorted({max(1, int(value)) for value in top_k_values})
    query_count = len(case_results)
    hit_counts = {value: 0 for value in normalized_top_k}
    top1_count = 0
    reciprocal_rank_sum = 0.0
    same_formula_query_count = 0
    same_polymorph_count = 0
    hard_negative_fp_count = 0

    for case in case_results:
        first_positive_rank = _int_or_none(case.get("first_positive_rank"))
        if first_positive_rank is not None and first_positive_rank > 0:
            reciprocal_rank_sum += 1.0 / float(first_positive_rank)
            if first_positive_rank == 1:
                top1_count += 1
            for top_k in normalized_top_k:
                if first_positive_rank <= top_k:
                    hit_counts[top_k] += 1

        same_formula_hard_negatives = case.get("same_formula_hard_negative_ids")
        top_same_formula_candidate = case.get("top_same_formula_candidate")
        has_same_formula_pool = bool(top_same_formula_candidate is not None or same_formula_hard_negatives)
        if has_same_formula_pool:
            same_formula_query_count += 1
            if bool(case.get("same_formula_candidate_is_positive")):
                same_polymorph_count += 1
            elif (
                isinstance(same_formula_hard_negatives, list)
                and top_same_formula_candidate in same_formula_hard_negatives
            ):
                hard_negative_fp_count += 1

    return {
        "query_count": query_count,
        "same_formula_query_count": same_formula_query_count,
        "top1_accuracy": round((top1_count / query_count) if query_count else 0.0, 6),
        "same_polymorph_accuracy": round(
            (same_polymorph_count / same_formula_query_count) if same_formula_query_count else 0.0,
            6,
        ),
        "hard_negative_fp_rate": round(
            (hard_negative_fp_count / same_formula_query_count) if same_formula_query_count else 0.0,
            6,
        ),
        "mrr": round((reciprocal_rank_sum / query_count) if query_count else 0.0, 6),
        "hits": {
            f"hit@{top_k}": round((hit_counts[top_k] / query_count) if query_count else 0.0, 6)
            for top_k in normalized_top_k
        },
    }


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    clamped = min(max(float(fraction), 0.0), 1.0)
    position = (len(sorted_values) - 1) * clamped
    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))
    if lower_index == upper_index:
        return float(sorted_values[lower_index])
    lower_value = float(sorted_values[lower_index])
    upper_value = float(sorted_values[upper_index])
    weight = position - float(lower_index)
    return lower_value + (upper_value - lower_value) * weight


def _bootstrap_retrieval_metrics(
    metrics_by_mode: Dict[str, Dict[str, Any]],
    modes: Sequence[str],
    top_k_values: Sequence[int],
    *,
    resamples: int,
    seed: int,
) -> Dict[str, Any]:
    safe_resamples = max(0, int(resamples))
    if safe_resamples <= 0:
        return {}

    headline_metric_names = (
        "top1_accuracy",
        "same_polymorph_accuracy",
        "hard_negative_fp_rate",
        "mrr",
    )
    bootstrap_metrics: Dict[str, Any] = {}
    for mode in modes:
        mode_metrics = metrics_by_mode.get(mode) if isinstance(metrics_by_mode.get(mode), dict) else {}
        case_results = mode_metrics.get("case_results")
        if not isinstance(case_results, list) or not case_results:
            continue

        rng = random.Random(int(seed))
        sampled_metrics: Dict[str, List[float]] = {name: [] for name in headline_metric_names}
        for _ in range(safe_resamples):
            sampled_cases = [case_results[rng.randrange(len(case_results))] for _ in range(len(case_results))]
            sample_metrics = _compute_headline_metrics_from_case_results(sampled_cases, top_k_values)
            for metric_name in headline_metric_names:
                sampled_metrics[metric_name].append(float(sample_metrics.get(metric_name) or 0.0))

        bootstrap_metrics[mode] = {
            "query_count": int(len(case_results)),
            "same_formula_query_count": int(mode_metrics.get("same_formula_query_count") or 0),
            "headline_metrics": {
                metric_name: {
                    "mean": round(sum(values) / len(values), 6) if values else 0.0,
                    "lower": round(_percentile(sorted(values), 0.025), 6) if values else 0.0,
                    "upper": round(_percentile(sorted(values), 0.975), 6) if values else 0.0,
                }
                for metric_name, values in sampled_metrics.items()
            },
        }

    return {
        "resample_unit": "query_case",
        "resamples": safe_resamples,
        "seed": int(seed),
        "confidence_level": 0.95,
        "interval_method": "percentile",
        "metrics": bootstrap_metrics,
    }


def _evaluate_query_set(
    store: SqliteQeKnowledgeStore,
    label_records: Dict[str, Dict[str, Any]],
    search_records: Dict[str, Dict[str, Any]],
    queries: Sequence[Dict[str, Any]],
    top_k_values: Sequence[int],
    *,
    query_search_mode: str = "service",
    candidate_limit: int = 120,
    search_limit: Optional[int] = None,
    expand_expected_positives_with_search_corpus: bool = False,
    include_families: Optional[set[str]] = None,
    exclude_families: Optional[set[str]] = None,
) -> Dict[str, Any]:
    top_k_values = sorted({max(1, int(value)) for value in top_k_values})
    hit_counts = {value: 0 for value in top_k_values}
    ndcg_sums = {value: 0.0 for value in top_k_values}
    reciprocal_rank_sum = 0.0
    query_type_stats: Dict[str, Dict[str, Any]] = {}
    query_results: List[Dict[str, Any]] = []

    for query in queries:
        case_id = str(query.get("case_id") or "").strip()
        base = label_records.get(case_id)
        if base is None:
            continue
        if not _family_selected(
            str(base.get("family") or ""),
            include_families,
            exclude_families,
        ):
            continue
        expected_positive_ids = {
            value for value in (query.get("expected_positive_ids") or []) if value in label_records
        }
        if not expected_positive_ids:
            expected_positive_ids = {
                other_id
                for other_id, record in label_records.items()
                if other_id != case_id and str(record.get("match_group")) == str(base.get("match_group"))
            }
        if expand_expected_positives_with_search_corpus:
            expected_positive_ids.update(
                other_id
                for other_id, record in search_records.items()
                if other_id != case_id and str(record.get("match_group")) == str(base.get("match_group"))
            )
        expected_positive_ids = sorted(expected_positive_ids)
        if not expected_positive_ids:
            continue

        filters = query.get("filters") if isinstance(query.get("filters"), dict) else {}
        safe_search_limit = max(max(top_k_values), int(search_limit or 10))
        if query_search_mode == "service":
            ranked_records = store.search_runs(
                filters=filters,
                query_text=str(query.get("query_text") or ""),
                candidate_limit=max(1, int(candidate_limit or 120)),
                limit=safe_search_limit,
            )
        elif query_search_mode == "exhaustive":
            ranked_records = _rank_search_records_exhaustive(
                search_records,
                filters=filters,
                query_text=str(query.get("query_text") or ""),
                candidate_limit=max(1, int(candidate_limit or len(search_records) or 1)),
                limit=safe_search_limit,
            )
        else:
            raise ValueError(f"unsupported query search mode: {query_search_mode}")
        ranked_ids = []
        for item in ranked_records:
            inferred_case_id = _infer_benchmark_case_id(item)
            if inferred_case_id:
                ranked_ids.append(inferred_case_id)
        first_positive_rank = None
        for index, ranked_id in enumerate(ranked_ids, start=1):
            if ranked_id in expected_positive_ids:
                first_positive_rank = index
                break

        query_type = str(query.get("query_type") or "generic").strip() or "generic"
        query_type_entry = query_type_stats.setdefault(
            query_type,
            {"query_count": 0, "hit_counts": {value: 0 for value in top_k_values}, "ndcg_sums": {value: 0.0 for value in top_k_values}, "mrr_sum": 0.0},
        )
        query_type_entry["query_count"] += 1

        if first_positive_rank is not None:
            reciprocal_rank_sum += 1.0 / float(first_positive_rank)
            query_type_entry["mrr_sum"] += 1.0 / float(first_positive_rank)
            for top_k in top_k_values:
                if first_positive_rank <= top_k:
                    hit_counts[top_k] += 1
                    query_type_entry["hit_counts"][top_k] += 1
        for top_k in top_k_values:
            ndcg_value = _ndcg_at_k(ranked_ids, expected_positive_ids, top_k)
            ndcg_sums[top_k] += ndcg_value
            query_type_entry["ndcg_sums"][top_k] += ndcg_value

        query_results.append(
            {
                "query_id": str(query.get("id") or ""),
                "case_id": case_id,
                "query_type": query_type,
                "query_text": str(query.get("query_text") or ""),
                "first_positive_rank": first_positive_rank,
                "expected_positive_ids": expected_positive_ids,
                "top_hits": [
                    {
                        "case_id": _infer_benchmark_case_id(item),
                        "score": (
                            (item.get("search_rank") or {}).get("hybrid_score")
                            if isinstance(item.get("search_rank"), dict)
                            else None
                        ),
                        "is_positive": (_infer_benchmark_case_id(item) or "") in expected_positive_ids,
                    }
                    for item in ranked_records[:5]
                ],
            }
        )

    query_count = len(query_results)
    query_type_breakdown = {
        query_type: {
            "query_count": int(stats["query_count"]),
            "mrr": round(
                (float(stats["mrr_sum"]) / float(stats["query_count"])) if stats["query_count"] else 0.0,
                6,
            ),
            "hits": {
                f"hit@{top_k}": round(
                    (float(stats["hit_counts"][top_k]) / float(stats["query_count"]))
                    if stats["query_count"]
                    else 0.0,
                    6,
                )
                for top_k in top_k_values
            },
            "ndcg": {
                f"ndcg@{top_k}": round(
                    (float(stats["ndcg_sums"][top_k]) / float(stats["query_count"]))
                    if stats["query_count"]
                    else 0.0,
                    6,
                )
                for top_k in top_k_values
            },
        }
        for query_type, stats in sorted(query_type_stats.items(), key=lambda item: item[0])
    }
    return {
        "query_count": query_count,
        "mrr": round((reciprocal_rank_sum / query_count) if query_count else 0.0, 6),
        "hits": {
            f"hit@{top_k}": round((hit_counts[top_k] / query_count) if query_count else 0.0, 6)
            for top_k in top_k_values
        },
        "ndcg": {
            f"ndcg@{top_k}": round((ndcg_sums[top_k] / query_count) if query_count else 0.0, 6)
            for top_k in top_k_values
        },
        "query_type_breakdown": query_type_breakdown,
        "query_results": query_results,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark structure-aware QE knowledge retrieval and ablation modes.",
    )
    parser.add_argument(
        "--dataset",
        default="synthetic_v1",
        help="Built-in dataset name. Default: synthetic_v1",
    )
    parser.add_argument(
        "--cases-json",
        help="Optional external case JSON path. When set, built-in dataset is ignored.",
    )
    parser.add_argument(
        "--output",
        help="Optional JSON output path.",
    )
    parser.add_argument(
        "--queries-json",
        help="Optional natural-language query benchmark JSON path for search_runs evaluation.",
    )
    parser.add_argument(
        "--corpus-json",
        help="Optional larger search corpus JSON path. Query labels still come from --cases-json.",
    )
    parser.add_argument(
        "--top-k",
        default="1,3,5",
        help="Comma-separated hit@k / nDCG@k values. Default: 1,3,5",
    )
    parser.add_argument(
        "--llm-summary-mode",
        default="case",
        choices=("case", "templated", "off"),
        help="How to populate llm_summary when building search documents. Default: case",
    )
    parser.add_argument(
        "--modes",
        default=",".join(DEFAULT_MODES),
        help="Comma-separated benchmark modes to run, or 'all'.",
    )
    parser.add_argument(
        "--query-search-mode",
        default="service",
        choices=("service", "exhaustive"),
        help="How to run NL query evaluation. 'service' uses search_runs; 'exhaustive' scores the full prepared corpus in-benchmark.",
    )
    parser.add_argument(
        "--search-candidate-limit",
        type=int,
        default=120,
        help="Candidate pool size for NL query evaluation.",
    )
    parser.add_argument(
        "--search-limit",
        type=int,
        default=10,
        help="Top-N retrieval depth returned for each NL query evaluation.",
    )
    parser.add_argument(
        "--expand-positives-with-search-corpus",
        action="store_true",
        help="For query evaluation, treat same-match-group cases from the larger search corpus as additional positives.",
    )
    parser.add_argument(
        "--query-families",
        help="Optional comma-separated family filter for evaluation queries only.",
    )
    parser.add_argument(
        "--exclude-query-families",
        help="Optional comma-separated family exclusion filter for evaluation queries only.",
    )
    parser.add_argument(
        "--family-holdout-folds",
        type=int,
        default=0,
        help="Optional deterministic family holdout fold count for retrieval evaluation.",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=0,
        help="Optional query-level bootstrap resample count for retrieval headline metrics.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=7,
        help="Random seed for optional query-level retrieval bootstrap.",
    )
    parser.add_argument(
        "--structure-core-group-scales",
        default="",
        help=(
            "Optional comma-separated overrides for structure_only_core_custom, "
            "for example 'formula=1.0,volume=0.5,local_env=1.0,fingerprint=1.0,symmetry=1.5'."
        ),
    )
    parser.add_argument(
        "--structure-core-label",
        default="custom",
        help="Optional label recorded for structure_only_core_custom results.",
    )
    return parser


def _parse_top_k_values(raw: str) -> List[int]:
    values: List[int] = []
    for token in str(raw or "").split(","):
        token = token.strip()
        if not token:
            continue
        values.append(max(1, int(token)))
    return values or [1, 3, 5]


def _parse_modes(raw: str) -> List[str]:
    tokens = _parse_csv_tokens(raw)
    if not tokens:
        return list(DEFAULT_MODES)
    if len(tokens) == 1 and tokens[0].lower() == "all":
        return list(ALL_MODES)
    seen: set[str] = set()
    modes: List[str] = []
    for token in tokens:
        if token not in ALL_MODES:
            raise ValueError(
                f"unsupported mode: {token}. supported modes: {', '.join(ALL_MODES)}"
            )
        if token in seen:
            continue
        seen.add(token)
        modes.append(token)
    return modes


def _parse_structure_core_group_scales(raw: str) -> Dict[str, float]:
    scales: Dict[str, float] = {
        group: 1.0 for group in STRUCTURE_ONLY_CORE_GROUP_NAMES
    }
    text = str(raw or "").strip()
    if not text:
        return scales
    for token in text.split(","):
        entry = str(token or "").strip()
        if not entry:
            continue
        if "=" not in entry:
            raise ValueError(
                "structure-core-group-scales entries must use group=value syntax."
            )
        key, value = entry.split("=", 1)
        group = str(key or "").strip()
        if group not in scales:
            raise ValueError(
                f"unsupported structure_only_core group: {group}. "
                f"supported groups: {', '.join(STRUCTURE_ONLY_CORE_GROUP_NAMES)}"
            )
        scales[group] = float(value)
    return scales


def _print_summary(results: Dict[str, Any]) -> None:
    print("mode                 top1     mrr      ndcg5    same_poly  hard_fp  hits")
    print("--------------------------------------------------------------------------------")
    custom_meta = (
        results.get("structure_only_core_custom")
        if isinstance(results.get("structure_only_core_custom"), dict)
        else {}
    )
    for mode in results.get("mode_order") or list(DEFAULT_MODES):
        metrics = results["metrics"][mode]
        mode_label = mode
        if mode == "structure_only_core_custom":
            custom_label = str(custom_meta.get("label") or "").strip()
            if custom_label:
                mode_label = f"core_custom[{custom_label}]"
        hit_text = ", ".join(
            f"{name}={value:.3f}" for name, value in sorted(metrics["hits"].items(), key=lambda item: item[0])
        )
        ndcg_items = metrics.get("ndcg") if isinstance(metrics.get("ndcg"), dict) else {}
        ndcg5 = float(ndcg_items.get("ndcg@5") or next(iter(ndcg_items.values()), 0.0))
        print(
            f"{mode_label:<20} "
            f"{metrics['top1_accuracy']:.3f}   "
            f"{metrics['mrr']:.3f}   "
            f"{ndcg5:.3f}   "
            f"{metrics.get('same_polymorph_accuracy', 0.0):.3f}   "
            f"{metrics.get('hard_negative_fp_rate', 0.0):.3f}   "
            f"{hit_text}"
        )
    holdout = results.get("family_holdout_evaluation")
    if isinstance(holdout, dict):
        weighted = holdout.get("weighted_average") if isinstance(holdout.get("weighted_average"), dict) else {}
        fold_count = int(holdout.get("fold_count") or 0)
        family_count = int(holdout.get("family_count") or 0)
        if fold_count >= 2:
            print("")
            print(
                f"family holdout weighted average ({fold_count} folds / {family_count} families)"
            )
            print("--------------------------------------------------------------------------------")
            for mode in results.get("mode_order") or list(DEFAULT_MODES):
                metrics = weighted.get(mode) if isinstance(weighted.get(mode), dict) else {}
                hit_text = ", ".join(
                    f"{name}={value:.3f}"
                    for name, value in sorted((metrics.get("hits") or {}).items(), key=lambda item: item[0])
                )
                ndcg_items = metrics.get("ndcg") if isinstance(metrics.get("ndcg"), dict) else {}
                ndcg5 = float(ndcg_items.get("ndcg@5") or next(iter(ndcg_items.values()), 0.0))
                print(
                    f"{mode:<20} "
                    f"{float(metrics.get('top1_accuracy') or 0.0):.3f}   "
                    f"{float(metrics.get('mrr') or 0.0):.3f}   "
                    f"{ndcg5:.3f}   "
                    f"{float(metrics.get('same_polymorph_accuracy') or 0.0):.3f}   "
                    f"{float(metrics.get('hard_negative_fp_rate') or 0.0):.3f}   "
                    f"{hit_text}"
                )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        global STRUCTURE_ONLY_CORE_CUSTOM_SCALES
        global STRUCTURE_ONLY_CORE_CUSTOM_LABEL
        STRUCTURE_ONLY_CORE_CUSTOM_SCALES = _parse_structure_core_group_scales(
            args.structure_core_group_scales
        )
        STRUCTURE_ONLY_CORE_CUSTOM_LABEL = str(args.structure_core_label or "custom").strip() or "custom"
        if args.cases_json:
            cases = _load_cases_from_json(Path(args.cases_json))
            dataset_name = str(Path(args.cases_json).name)
        else:
            if str(args.dataset).strip() != "synthetic_v1":
                raise ValueError("The only supported built-in dataset is synthetic_v1.")
            cases = _build_case_summaries(_build_case_specs())
            dataset_name = "synthetic_v1"

        _ensure_unique_case_ids(cases, label="cases-json")
        corpus_cases = _load_cases_from_json(Path(args.corpus_json)) if args.corpus_json else []
        if corpus_cases:
            _ensure_unique_case_ids(corpus_cases, label="corpus-json")
            _assert_disjoint_case_ids(
                cases,
                corpus_cases,
                left_label="cases-json",
                right_label="corpus-json",
            )

        top_k_values = _parse_top_k_values(args.top_k)
        selected_modes = _parse_modes(str(args.modes))
        queries = _load_queries_from_json(Path(args.queries_json)) if args.queries_json else []
        include_families = _normalize_family_filter(_parse_csv_tokens(args.query_families))
        exclude_families = _normalize_family_filter(_parse_csv_tokens(args.exclude_query_families))
        family_holdout_folds = max(0, int(args.family_holdout_folds or 0))
        bootstrap_resamples = max(0, int(args.bootstrap_resamples or 0))
        os.environ["QE_KNOWLEDGE_VECTOR_ENABLED"] = "false"
        with tempfile.TemporaryDirectory(prefix="qe-benchmark-") as tmp_dir:
            store = SqliteQeKnowledgeStore(str(Path(tmp_dir) / "benchmark.db"))
            records = _prepare_records(store, cases, llm_summary_mode="off")
            results = {
                "dataset": dataset_name,
                "record_count": len(records),
                "query_count": sum(1 for record in records.values() if bool(record.get("query"))),
                "search_corpus_record_count": len(records) + len(corpus_cases),
                "top_k_values": top_k_values,
                "mode_order": selected_modes,
                "query_family_filters": {
                    "include": sorted(include_families) if include_families else [],
                    "exclude": sorted(exclude_families) if exclude_families else [],
                },
                "metrics": {
                    mode: _evaluate_mode(
                        mode,
                        records,
                        top_k_values,
                        include_families=include_families,
                        exclude_families=exclude_families,
                    )
                    for mode in selected_modes
                },
                "structure_only_core_custom": {
                    "label": STRUCTURE_ONLY_CORE_CUSTOM_LABEL,
                    "group_scales": {
                        group: round(float(STRUCTURE_ONLY_CORE_CUSTOM_SCALES.get(group) or 1.0), 6)
                        for group in STRUCTURE_ONLY_CORE_GROUP_NAMES
                    },
                },
            }
            if family_holdout_folds >= 2:
                results["family_holdout_evaluation"] = _evaluate_family_holdout(
                    selected_modes,
                    records,
                    top_k_values,
                    include_families=include_families,
                    exclude_families=exclude_families,
                    fold_count=family_holdout_folds,
                )
            if bootstrap_resamples >= 1:
                results["retrieval_bootstrap"] = _bootstrap_retrieval_metrics(
                    results["metrics"],
                    selected_modes,
                    top_k_values,
                    resamples=bootstrap_resamples,
                    seed=int(args.bootstrap_seed),
                )
            if queries:
                search_variants = {}
                search_cases = list(cases) + list(corpus_cases)
                for llm_mode in ("off", str(args.llm_summary_mode).strip() or "case"):
                    variant_store = SqliteQeKnowledgeStore(str(Path(tmp_dir) / f"search-{llm_mode}.db"))
                    variant_records = _prepare_records(variant_store, search_cases, llm_summary_mode=llm_mode)
                    search_variants[llm_mode] = _evaluate_query_set(
                        variant_store,
                        records,
                        variant_records,
                        queries,
                        top_k_values,
                        query_search_mode=str(args.query_search_mode),
                        candidate_limit=max(1, int(args.search_candidate_limit or 120)),
                        search_limit=max(1, int(args.search_limit or 10)),
                        expand_expected_positives_with_search_corpus=bool(
                            args.expand_positives_with_search_corpus
                        ),
                        include_families=include_families,
                        exclude_families=exclude_families,
                    )
                results["query_evaluation"] = {
                    "queries_json": str(args.queries_json),
                    "search_corpus_json": str(args.corpus_json or ""),
                    "llm_summary_mode": str(args.llm_summary_mode),
                    "query_search_mode": str(args.query_search_mode),
                    "search_candidate_limit": max(1, int(args.search_candidate_limit or 120)),
                    "search_limit": max(1, int(args.search_limit or 10)),
                    "expand_expected_positives_with_search_corpus": bool(
                        args.expand_positives_with_search_corpus
                    ),
                    "without_llm_summary": search_variants.get("off"),
                    "with_llm_summary": search_variants.get(str(args.llm_summary_mode)),
                }
    except Exception as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1

    _print_summary(results)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
