#!/usr/bin/env python3
"""Replay the S2 retrieval-weight sensitivity on independently rebuilt descriptors.

This evaluator implements the same scalar score, lexicographic case-ID tie-break,
five-fold composition split, and train/validation/test selection used for the
committed sensitivity analysis.  It computes only the headline retrieval metrics
needed by the sensitivity study and therefore avoids materializing full rankings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np


TERM_NAMES: Tuple[str, ...] = (
    "formula_mismatch",
    "reduced_formula_mismatch",
    "volume_per_atom",
    "lattice_anisotropy",
    "primitive_volume_per_atom",
    "nn_distance_median",
    "coordination_proxy",
    "fingerprint",
    "spacegroup_bonus",
    "spacegroup_penalty",
    "crystal_system_bonus",
    "crystal_system_penalty",
    "species_count_bonus",
    "species_count_penalty",
)
DEFAULT_WEIGHTS: Dict[str, float] = {
    "formula_mismatch": 0.50,
    "reduced_formula_mismatch": 0.15,
    "volume_per_atom": 0.25,
    "lattice_anisotropy": 0.08,
    "primitive_volume_per_atom": 0.12,
    "nn_distance_median": 0.08,
    "coordination_proxy": 0.06,
    "fingerprint": 0.12,
    "spacegroup_bonus": 0.08,
    "spacegroup_penalty": 0.08,
    "crystal_system_bonus": 0.03,
    "crystal_system_penalty": 0.03,
    "species_count_bonus": 0.03,
    "species_count_penalty": 0.03,
}
WEIGHT_GROUPS: Dict[str, List[str]] = {
    "formula": ["formula_mismatch", "reduced_formula_mismatch"],
    "volume": ["volume_per_atom", "primitive_volume_per_atom"],
    "local_env": ["lattice_anisotropy", "nn_distance_median", "coordination_proxy"],
    "fingerprint": ["fingerprint"],
    "symmetry": [
        "spacegroup_bonus",
        "spacegroup_penalty",
        "crystal_system_bonus",
        "crystal_system_penalty",
        "species_count_bonus",
        "species_count_penalty",
    ],
}
SCALE_GRID: Tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5)
OBJECTIVE_ORDER: Tuple[str, ...] = (
    "same_polymorph_accuracy",
    "hard_negative_fp_rate",
    "mrr",
    "top1_accuracy",
)


def _number(value: Any) -> float:
    if value is None or isinstance(value, bool):
        return np.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _load_cases(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError(f"expected a JSON list of case objects: {path}")
    return payload


class RetrievalArrays:
    def __init__(self, cases: Sequence[Dict[str, Any]]) -> None:
        self.count = len(cases)
        self.ids = np.asarray([str(case.get("id") or "") for case in cases], dtype=object)
        if len(set(self.ids.tolist())) != self.count:
            raise ValueError("case IDs must be unique")
        ordered_ids = sorted(self.ids.tolist())
        id_rank_by_value = {case_id: rank for rank, case_id in enumerate(ordered_ids)}
        self.id_ranks = np.asarray([id_rank_by_value[value] for value in self.ids], dtype=np.int64)
        self.match_groups = np.asarray(
            [str(case.get("match_group") or "") for case in cases], dtype=object
        )
        self.query = np.asarray([bool(case.get("query")) for case in cases], dtype=bool)
        self.families = np.asarray(
            [
                str((case.get("metadata") or {}).get("family") or case.get("formula") or "")
                for case in cases
            ],
            dtype=object,
        )

        descriptors: List[Dict[str, Any]] = []
        for case in cases:
            summary = case.get("summary") if isinstance(case.get("summary"), dict) else {}
            structure = (
                summary.get("structure") if isinstance(summary.get("structure"), dict) else {}
            )
            desc = structure.get("descriptors")
            descriptors.append(desc if isinstance(desc, dict) else {})

        self.formulas = np.asarray(
            [
                "".join(
                    f"{element}{count if int(count) != 1 else ''}"
                    for element, count in sorted((desc.get("species_counts") or {}).items())
                )
                for desc in descriptors
            ],
            dtype=object,
        )
        self.reduced_formulas = np.asarray(
            [str(desc.get("reduced_formula") or "") for desc in descriptors], dtype=object
        )
        self.volume = np.asarray(
            [_number(desc.get("volume_per_atom_bohr3")) for desc in descriptors], dtype=float
        )
        self.lattice = np.asarray(
            [_number(desc.get("lattice_anisotropy")) for desc in descriptors], dtype=float
        )
        self.primitive_volume = np.asarray(
            [_number(desc.get("primitive_volume_per_atom_bohr3")) for desc in descriptors],
            dtype=float,
        )
        self.nn_distance = np.asarray(
            [_number(desc.get("nn_distance_median_bohr")) for desc in descriptors], dtype=float
        )
        self.coordination = np.asarray(
            [_number(desc.get("coordination_proxy_median")) for desc in descriptors], dtype=float
        )
        self.spacegroup = np.asarray(
            [_number(desc.get("spacegroup_number")) for desc in descriptors], dtype=float
        )
        self.crystal_system = np.asarray(
            [str(desc.get("crystal_system") or "").lower() for desc in descriptors], dtype=object
        )
        self.species_count = np.asarray(
            [_number(desc.get("species_count")) for desc in descriptors], dtype=float
        )
        fingerprints: List[List[float]] = []
        for desc in descriptors:
            raw = desc.get("fingerprint_v1")
            if isinstance(raw, list) and raw:
                fingerprints.append([_number(item) for item in raw])
            else:
                fingerprints.append([])
        width = max((len(row) for row in fingerprints), default=0)
        self.fingerprint = np.full((self.count, width), np.nan, dtype=float)
        for index, row in enumerate(fingerprints):
            self.fingerprint[index, : len(row)] = row

    @staticmethod
    def _relative_diff(base: float, candidates: np.ndarray) -> np.ndarray:
        if np.isnan(base):
            return np.ones(candidates.shape, dtype=float)
        valid = ~np.isnan(candidates)
        output = np.ones(candidates.shape, dtype=float)
        output[valid] = np.minimum(
            np.abs(base - candidates[valid]) / max(abs(base), 1.0e-9), 1.0
        )
        return output

    def _fingerprint_distance(self, index: int) -> np.ndarray:
        base = self.fingerprint[index]
        if base.size == 0 or np.all(np.isnan(base)):
            return np.ones(self.count, dtype=float)
        valid = ~np.isnan(self.fingerprint) & ~np.isnan(base)[None, :]
        denom = np.maximum(np.maximum(np.abs(base)[None, :], np.abs(self.fingerprint)), 1.0)
        diffs = np.minimum(np.abs(base[None, :] - self.fingerprint) / denom, 1.0)
        diffs[~valid] = 0.0
        counts = valid.sum(axis=1)
        output = np.ones(self.count, dtype=float)
        usable = counts > 0
        output[usable] = np.minimum(diffs[usable].sum(axis=1) / counts[usable], 1.0)
        return output

    @staticmethod
    def _symmetry_terms(base: Any, values: np.ndarray, *, numeric: bool) -> Tuple[np.ndarray, np.ndarray]:
        if numeric:
            comparable = (~np.isnan(values)) & (not np.isnan(float(base)))
        else:
            comparable = (values != "") & (str(base) != "")
        equal = comparable & (values == base)
        mismatch = comparable & ~equal
        return equal.astype(float), -mismatch.astype(float)

    def components(self, index: int) -> np.ndarray:
        values = np.zeros((len(TERM_NAMES), self.count), dtype=float)
        values[0] = -(self.formulas != self.formulas[index]).astype(float)
        reduced_comparable = (self.reduced_formulas != "") & (self.reduced_formulas[index] != "")
        values[1] = -(reduced_comparable & (self.reduced_formulas != self.reduced_formulas[index])).astype(float)
        values[2] = -self._relative_diff(self.volume[index], self.volume)
        values[3] = -self._relative_diff(self.lattice[index], self.lattice)
        values[4] = -self._relative_diff(self.primitive_volume[index], self.primitive_volume)
        values[5] = -self._relative_diff(self.nn_distance[index], self.nn_distance)
        values[6] = -self._relative_diff(self.coordination[index], self.coordination)
        values[7] = -self._fingerprint_distance(index)
        values[8], values[9] = self._symmetry_terms(
            self.spacegroup[index], self.spacegroup, numeric=True
        )
        values[10], values[11] = self._symmetry_terms(
            self.crystal_system[index], self.crystal_system, numeric=False
        )
        values[12], values[13] = self._symmetry_terms(
            self.species_count[index], self.species_count, numeric=True
        )
        return values


def _weight_vector(weights: Mapping[str, float]) -> np.ndarray:
    return np.asarray([float(weights[name]) for name in TERM_NAMES], dtype=float)


def _evaluate(
    arrays: RetrievalArrays,
    weights: Sequence[Mapping[str, float]],
    query_indices: Iterable[int],
) -> List[Dict[str, Any]]:
    weight_matrix = np.vstack([_weight_vector(item) for item in weights])
    config_count = weight_matrix.shape[0]
    query_count = np.zeros(config_count, dtype=np.int64)
    top1 = np.zeros(config_count, dtype=np.int64)
    reciprocal = np.zeros(config_count, dtype=float)
    same_count = np.zeros(config_count, dtype=np.int64)
    same_correct = np.zeros(config_count, dtype=np.int64)
    hits = {1: np.zeros(config_count, dtype=np.int64), 3: np.zeros(config_count, dtype=np.int64), 5: np.zeros(config_count, dtype=np.int64)}

    for index in query_indices:
        positive = (arrays.match_groups == arrays.match_groups[index])
        positive[index] = False
        if not np.any(positive):
            continue
        components = arrays.components(index)
        scores = np.ones((config_count, arrays.count), dtype=float)
        for term_index in range(len(TERM_NAMES)):
            scores += weight_matrix[:, term_index, None] * components[term_index][None, :]
        np.clip(scores, 0.0, 1.0, out=scores)
        scores[:, index] = -np.inf

        positive_scores = scores[:, positive]
        best_positive_score = positive_scores.max(axis=1)
        positive_id_ranks = arrays.id_ranks[positive]
        best_positive_id = np.max(
            np.where(positive_scores == best_positive_score[:, None], positive_id_ranks[None, :], -1),
            axis=1,
        )
        outranks = (scores > best_positive_score[:, None]) | (
            (scores == best_positive_score[:, None])
            & (arrays.id_ranks[None, :] > best_positive_id[:, None])
        )
        ranks = 1 + outranks.sum(axis=1)

        # The benchmark's controlled comparison pool always includes all
        # positives, including a positive expressed in a different cell size,
        # plus non-positive records having the exact stored-cell formula.
        comparison_pool = positive | (arrays.formulas == arrays.formulas[index])
        comparison_pool[index] = False
        same_scores = scores[:, comparison_pool]
        best_same_score = same_scores.max(axis=1)
        same_id_ranks = arrays.id_ranks[comparison_pool]
        best_same_id = np.max(
            np.where(same_scores == best_same_score[:, None], same_id_ranks[None, :], -1),
            axis=1,
        )
        chosen_same = np.asarray(
            [np.flatnonzero(arrays.id_ranks == rank)[0] for rank in best_same_id], dtype=np.int64
        )

        query_count += 1
        top1 += ranks == 1
        reciprocal += 1.0 / ranks
        same_count += 1
        same_correct += arrays.match_groups[chosen_same] == arrays.match_groups[index]
        for cutoff in hits:
            hits[cutoff] += ranks <= cutoff

    output: List[Dict[str, Any]] = []
    for config_index in range(config_count):
        q = int(query_count[config_index])
        same = int(same_count[config_index])
        same_accuracy = float(same_correct[config_index]) / same if same else 0.0
        output.append(
            {
                "query_count": q,
                "same_formula_query_count": same,
                "top1_accuracy": round(float(top1[config_index]) / q if q else 0.0, 6),
                "mrr": round(float(reciprocal[config_index]) / q if q else 0.0, 6),
                "same_polymorph_accuracy": round(same_accuracy, 6),
                "hard_negative_fp_rate": round(1.0 - same_accuracy if same else 0.0, 6),
                "hits": {
                    f"hit@{cutoff}": round(float(counts[config_index]) / q if q else 0.0, 6)
                    for cutoff, counts in hits.items()
                },
            }
        )
    return output


def _scaled_weights(group_scales: Mapping[str, float]) -> Dict[str, float]:
    weights = dict(DEFAULT_WEIGHTS)
    for group, scale in group_scales.items():
        for term in WEIGHT_GROUPS[group]:
            weights[term] = DEFAULT_WEIGHTS[term] * float(scale)
    return weights


def _objective(metrics: Mapping[str, Any]) -> Tuple[float, float, float, float]:
    return (
        float(metrics["same_polymorph_accuracy"]),
        -float(metrics["hard_negative_fp_rate"]),
        float(metrics["mrr"]),
        float(metrics["top1_accuracy"]),
    )


def _delta(metrics: Mapping[str, Any], reference: Mapping[str, Any]) -> Dict[str, float]:
    return {
        f"delta_{name}": round(float(metrics[name]) - float(reference[name]), 6)
        for name in (
            "top1_accuracy",
            "mrr",
            "same_polymorph_accuracy",
            "hard_negative_fp_rate",
        )
    }


def _split(arrays: RetrievalArrays) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    families = sorted({str(arrays.families[index]) for index in np.flatnonzero(arrays.query)})
    if len(families) < 5:
        raise ValueError("at least five query families are required")
    folds = [families[index::5] for index in range(5)]
    split_families = {
        "train": folds[0] + folds[1] + folds[2],
        "validation": folds[3],
        "test": folds[4],
    }
    indices = {
        name: np.flatnonzero(arrays.query & np.isin(arrays.families, values))
        for name, values in split_families.items()
    }
    payload = {
        "family_fold_count": 5,
        "train_family_count": len(split_families["train"]),
        "validation_family_count": len(split_families["validation"]),
        "test_family_count": len(split_families["test"]),
        "train_families": split_families["train"],
        "validation_families": split_families["validation"],
        "test_families": split_families["test"],
    }
    return payload, indices


def _make_grid_configs() -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
    scales: List[Dict[str, float]] = []
    weights: List[Dict[str, float]] = []
    for symmetry in SCALE_GRID:
        for volume in SCALE_GRID:
            group_scales = {name: 1.0 for name in WEIGHT_GROUPS}
            group_scales["symmetry"] = symmetry
            group_scales["volume"] = volume
            scales.append(group_scales)
            weights.append(_scaled_weights(group_scales))
    return scales, weights


def _sensitivity(
    arrays: RetrievalArrays,
    validation_indices: np.ndarray,
    reference: Mapping[str, Any],
) -> Dict[str, Any]:
    configs: List[Dict[str, float]] = []
    descriptors: List[Tuple[str, str, float]] = []
    for group in WEIGHT_GROUPS:
        for scale in SCALE_GRID:
            group_scales = {name: 1.0 for name in WEIGHT_GROUPS}
            group_scales[group] = scale
            configs.append(_scaled_weights(group_scales))
            descriptors.append(("group", group, scale))
    for term in sorted(TERM_NAMES):
        for scale in SCALE_GRID:
            weights = dict(DEFAULT_WEIGHTS)
            weights[term] *= scale
            configs.append(weights)
            descriptors.append(("term", term, scale))

    metrics = _evaluate(arrays, configs, validation_indices)
    group_sweeps: Dict[str, List[Dict[str, Any]]] = {name: [] for name in WEIGHT_GROUPS}
    term_sweeps: Dict[str, List[Dict[str, Any]]] = {name: [] for name in sorted(TERM_NAMES)}
    for weights, descriptor, result in zip(configs, descriptors, metrics):
        kind, name, scale = descriptor
        row: Dict[str, Any] = {"scale": scale}
        if kind == "group":
            row["keys"] = WEIGHT_GROUPS[name]
        else:
            row["weight"] = round(weights[name], 6)
        row["metrics"] = result
        row["delta"] = _delta(result, reference)
        (group_sweeps if kind == "group" else term_sweeps)[name].append(row)
    return {
        "reference_split": "validation",
        "reference_weights": dict(DEFAULT_WEIGHTS),
        "reference_metrics": dict(reference),
        "group_sweeps": group_sweeps,
        "term_sweeps": term_sweeps,
    }


def run(input_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cases = _load_cases(input_path)
    arrays = RetrievalArrays(cases)
    split_payload, split_indices = _split(arrays)
    grid_scales, grid_weights = _make_grid_configs()
    train_metrics = _evaluate(arrays, grid_weights, split_indices["train"])
    ranked = sorted(
        range(len(grid_weights)),
        key=lambda index: (_objective(train_metrics[index]), tuple(grid_scales[index].values())),
        reverse=True,
    )
    top_train = ranked[:10]
    shortlist = ranked[:5]
    validation_metrics = _evaluate(
        arrays, [grid_weights[index] for index in shortlist], split_indices["validation"]
    )
    selected_position = max(
        range(len(shortlist)), key=lambda position: _objective(validation_metrics[position])
    )
    selected_index = shortlist[selected_position]

    default_weights = dict(DEFAULT_WEIGHTS)
    selected_weights = grid_weights[selected_index]
    default_metrics = {
        name: _evaluate(arrays, [default_weights], indices)[0]
        for name, indices in split_indices.items()
    }
    selected_metrics = {
        "train": train_metrics[selected_index],
        "validation": validation_metrics[selected_position],
        "test": _evaluate(arrays, [selected_weights], split_indices["test"])[0],
    }

    top_rows = [
        {
            "group_scales": grid_scales[index],
            "train_metrics": train_metrics[index],
            "train_objective": list(_objective(train_metrics[index])),
        }
        for index in top_train
    ]
    validation_rows = []
    for position, index in enumerate(shortlist):
        validation_rows.append(
            {
                "group_scales": grid_scales[index],
                "train_metrics": train_metrics[index],
                "validation_metrics": validation_metrics[position],
                "validation_objective": list(_objective(validation_metrics[position])),
            }
        )

    grid_payload = {
        "dataset": input_path.name,
        "record_count": arrays.count,
        "query_count": int(arrays.query.sum()),
        "top_k_values": [1, 3, 5],
        "objective_order": list(OBJECTIVE_ORDER),
        "split": split_payload,
        "weight_groups": WEIGHT_GROUPS,
        "scale_grid": list(SCALE_GRID),
        "search_method": "grid",
        "grid_groups": ["symmetry", "volume"],
        "passes": 2,
        "validation_candidates": 5,
        "max_grid_configs": 500,
        "default_weights": default_weights,
        "search": {
            "method": "grid",
            "grid_groups": ["symmetry", "volume"],
            "total_grid_config_count": len(grid_weights),
            "visited_train_config_count": len(grid_weights),
            "top_train_configs": top_rows,
            "validation_shortlist": validation_rows,
            "selected_group_scales": grid_scales[selected_index],
            "selected_weights": selected_weights,
        },
        "metrics": {"default": default_metrics, "selected": selected_metrics},
        "sensitivity": _sensitivity(
            arrays, split_indices["validation"], default_metrics["validation"]
        ),
    }

    swapped = dict(DEFAULT_WEIGHTS)
    swapped["volume_per_atom"], swapped["fingerprint"] = (
        swapped["fingerprint"],
        swapped["volume_per_atom"],
    )
    swapped_metrics = {
        name: _evaluate(arrays, [swapped], indices)[0]
        for name, indices in split_indices.items()
    }
    swap_payload = {
        "dataset": input_path.name,
        "split": {
            key: value
            for key, value in split_payload.items()
            if key.endswith("_count") or key == "family_fold_count"
        },
        "default_weights": default_weights,
        "swapped_weights": swapped,
        "metrics": {
            "default": default_metrics,
            "swapped_volume_fingerprint": swapped_metrics,
        },
    }
    return grid_payload, swap_payload


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "data/benchmark_data/public_mini_polymorph_v2_candidate_617f.independent.json"
        ),
    )
    parser.add_argument(
        "--grid-output",
        type=Path,
        default=Path(
            "data/benchmark/public_mini_polymorph_v2_candidate_617f.independent_grid_symmetry_volume_sensitivity.json"
        ),
    )
    parser.add_argument(
        "--swap-output",
        type=Path,
        default=Path(
            "data/benchmark/public_mini_polymorph_v2_candidate_617f.independent_volume_fingerprint_swap_sensitivity.json"
        ),
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    grid_payload, swap_payload = run(args.input)
    args.grid_output.parent.mkdir(parents=True, exist_ok=True)
    args.swap_output.parent.mkdir(parents=True, exist_ok=True)
    args.grid_output.write_text(json.dumps(grid_payload, indent=2) + "\n", encoding="utf-8")
    args.swap_output.write_text(json.dumps(swap_payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "selected_group_scales": grid_payload["search"]["selected_group_scales"],
                "default_test": grid_payload["metrics"]["default"]["test"],
                "selected_test": grid_payload["metrics"]["selected"]["test"],
                "swapped_test": swap_payload["metrics"]["swapped_volume_fingerprint"]["test"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
