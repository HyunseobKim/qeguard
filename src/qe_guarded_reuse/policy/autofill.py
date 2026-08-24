from __future__ import annotations

import math

from typing import Any, Dict, List, Optional, Sequence, Tuple

_AUTOFILL_FIELD_SPECS = (
    {
        "bundle_key": "xc_functional",
        "transfer_class": "method_declared",
        "group_names": {"system"},
        "field_names": {"input_dft", "xc_functional", "functional", "xc"},
    },
    {
        "bundle_key": "ecutwfc_Ry",
        "transfer_class": "representation_invariant",
        "group_names": {"system"},
        "field_names": {"ecutwfc"},
    },
    {
        "bundle_key": "ecutrho_Ry",
        "transfer_class": "representation_invariant",
        "group_names": {"system"},
        "field_names": {"ecutrho"},
    },
    {
        "bundle_key": "smearing",
        "transfer_class": "workflow_sensitive",
        "group_names": {"system"},
        "field_names": {"smearing"},
    },
    {
        "bundle_key": "degauss_Ry",
        "transfer_class": "workflow_sensitive",
        "group_names": {"system"},
        "field_names": {"degauss"},
    },
    {
        "bundle_key": "occupation_strategy",
        "transfer_class": "workflow_sensitive",
        "group_names": {"system"},
        "field_names": {"occupations", "occupation_strategy"},
    },
)
_AUTOFILL_BUNDLE_TRANSFER_CLASSES = {
    str(spec["bundle_key"]): str(spec.get("transfer_class") or "representation_invariant")
    for spec in _AUTOFILL_FIELD_SPECS
}
_AUTOFILL_BUNDLE_TRANSFER_CLASSES["kgrid"] = "representation_derived"

_METHOD_SIGNATURE_FIELDS = (
    "code",
    "input_dft",
    "spin_mode",
    "spin_orbit",
    "assume_isolated",
    "tot_charge",
    "vdw_correction",
)
_METHOD_SIGNATURE_STRUCTURED_FIELDS = (
    "hubbard_parameters",
    "hybrid_parameters",
)
_OBJECTIVE_ALIASES = {
    "energy": "total_energy",
    "total-energy": "total_energy",
    "force": "forces",
    "density-of-states": "dos",
    "density_of_states": "dos",
    "bands": "band_structure",
    "band": "band_structure",
    "vibration": "phonons",
    "vibrations": "phonons",
    "phonon": "phonons",
}
_ACCURACY_TIER_RANK = {"screening": 0, "standard": 1, "high_accuracy": 2}
_ACCURACY_TOLERANCE_FIELDS = (
    "energy_tolerance_meV_per_atom",
    "force_tolerance_eV_per_A",
    "phonon_tolerance_cm-1",
)
_OBJECTIVE_TOLERANCE_FIELD = {
    "total_energy": "energy_tolerance_meV_per_atom",
    "forces": "force_tolerance_eV_per_A",
    "phonons": "phonon_tolerance_cm-1",
}


def _safe_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(str(value).strip())
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def _safe_nonnegative_float(value: Any) -> Optional[float]:
    parsed = _safe_float(value)
    return parsed if parsed is not None and parsed >= 0.0 else None


def _normalise_token(value: Any) -> Optional[str]:
    if value is None:
        return None
    token = str(value).strip().lower().replace(" ", "_")
    return token or None


def _normalise_objective(value: Any) -> Optional[str]:
    if isinstance(value, dict):
        value = value.get("property") or value.get("objective") or value.get("name")
    token = _normalise_token(value)
    if token is None:
        return None
    return _OBJECTIVE_ALIASES.get(token, token)


def _canonical_method_value(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(
            sorted(
                (str(key), _canonical_method_value(item))
                for key, item in value.items()
            )
        )
    if isinstance(value, (list, tuple)):
        return tuple(_canonical_method_value(item) for item in value)
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return _normalise_token(value)


def _extract_method_signature(record: Any) -> Dict[str, Any]:
    payload = record if isinstance(record, dict) else {}
    explicit = payload.get("method_signature")
    if isinstance(explicit, dict):
        return explicit
    calculation = payload.get("calculation") if isinstance(payload.get("calculation"), dict) else {}
    nested = calculation.get("method_signature")
    if isinstance(nested, dict):
        return nested
    signature: Dict[str, Any] = {}
    for field_name in _METHOD_SIGNATURE_FIELDS:
        if field_name in calculation:
            signature[field_name] = calculation.get(field_name)
    if "xc_functional" in calculation and "input_dft" not in signature:
        signature["input_dft"] = calculation.get("xc_functional")
    if isinstance(calculation.get("pseudopotentials"), dict):
        signature["pseudopotentials"] = calculation.get("pseudopotentials")
    for field_name in _METHOD_SIGNATURE_STRUCTURED_FIELDS:
        if isinstance(calculation.get(field_name), dict):
            signature[field_name] = calculation.get(field_name)
    return signature


def evaluate_method_compatibility(
    candidate_record: Dict[str, Any],
    requested_method_signature: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare method-defining settings before numerical parameters are reused.

    The comparison is intentionally asymmetric: only fields declared by the
    target request are requirements. Pseudopotentials are compared by SHA-256
    when the target provides it and otherwise by filename.
    """

    requested = requested_method_signature if isinstance(requested_method_signature, dict) else {}
    if not requested:
        return {
            "status": "not_requested",
            "reasons": [],
            "matched_fields": [],
            "candidate_signature_present": bool(_extract_method_signature(candidate_record)),
        }

    candidate = _extract_method_signature(candidate_record)
    reasons: List[str] = []
    matched_fields: List[str] = []
    for field_name in _METHOD_SIGNATURE_FIELDS:
        if field_name not in requested:
            continue
        requested_value = requested.get(field_name)
        if field_name not in candidate:
            reasons.append(f"missing_method_field:{field_name}")
            continue
        candidate_value = candidate.get(field_name)
        if candidate_value is None and field_name not in {"assume_isolated", "vdw_correction"}:
            reasons.append(f"missing_method_field:{field_name}")
            continue
        if field_name == "spin_orbit":
            equal = bool(candidate_value) == bool(requested_value)
        elif field_name == "tot_charge":
            candidate_number = _safe_float(candidate_value)
            requested_number = _safe_float(requested_value)
            equal = (
                candidate_number is not None
                and requested_number is not None
                and math.isclose(candidate_number, requested_number, rel_tol=0.0, abs_tol=1.0e-12)
            )
        else:
            equal = _normalise_token(candidate_value) == _normalise_token(requested_value)
        if equal:
            matched_fields.append(field_name)
        else:
            reasons.append(f"method_mismatch:{field_name}")

    for field_name in _METHOD_SIGNATURE_STRUCTURED_FIELDS:
        if field_name not in requested:
            continue
        if field_name not in candidate:
            reasons.append(f"missing_method_field:{field_name}")
            continue
        if _canonical_method_value(candidate.get(field_name)) == _canonical_method_value(
            requested.get(field_name)
        ):
            matched_fields.append(field_name)
        else:
            reasons.append(f"method_mismatch:{field_name}")

    requested_pseudos = requested.get("pseudopotentials")
    if isinstance(requested_pseudos, dict):
        candidate_pseudos = candidate.get("pseudopotentials")
        candidate_pseudos = candidate_pseudos if isinstance(candidate_pseudos, dict) else {}
        requested_species = {str(species) for species in requested_pseudos}
        candidate_species = {str(species) for species in candidate_pseudos}
        if candidate_species - requested_species:
            reasons.append("method_mismatch:pseudopotential_species")
        for species, requested_pseudo in requested_pseudos.items():
            species_key = str(species)
            candidate_pseudo = candidate_pseudos.get(species)
            if candidate_pseudo is None:
                candidate_pseudo = candidate_pseudos.get(species_key)
            if not isinstance(candidate_pseudo, dict):
                reasons.append(f"missing_pseudopotential:{species_key}")
                continue
            requested_pseudo = requested_pseudo if isinstance(requested_pseudo, dict) else {
                "filename": requested_pseudo
            }
            requested_sha = _normalise_token(requested_pseudo.get("sha256"))
            candidate_sha = _normalise_token(candidate_pseudo.get("sha256"))
            requested_filename = _normalise_token(requested_pseudo.get("filename"))
            candidate_filename = _normalise_token(candidate_pseudo.get("filename"))
            if requested_sha:
                if not candidate_sha:
                    reasons.append(f"missing_pseudopotential_sha256:{species_key}")
                elif candidate_sha != requested_sha:
                    reasons.append(f"pseudopotential_mismatch:{species_key}")
                else:
                    matched_fields.append(f"pseudopotential:{species_key}")
            elif requested_filename:
                if not candidate_filename:
                    reasons.append(f"missing_pseudopotential_filename:{species_key}")
                elif candidate_filename != requested_filename:
                    reasons.append(f"pseudopotential_mismatch:{species_key}")
                else:
                    matched_fields.append(f"pseudopotential:{species_key}")

    mismatch = any(
        reason.startswith(("method_mismatch:", "pseudopotential_mismatch:"))
        for reason in reasons
    )
    status = "incompatible" if mismatch else ("insufficient_metadata" if reasons else "compatible")
    return {
        "status": status,
        "reasons": reasons,
        "matched_fields": sorted(set(matched_fields)),
        "candidate_signature_present": bool(candidate),
    }


def evaluate_objective_compatibility(
    candidate_record: Dict[str, Any],
    requested_scientific_objective: Any,
) -> Dict[str, Any]:
    """Check whether convergence evidence was established for the requested property."""

    requested = _normalise_objective(requested_scientific_objective)
    if requested is None:
        return {"status": "not_requested", "reasons": [], "requested_objective": None}
    if requested not in _OBJECTIVE_TOLERANCE_FIELD:
        return {
            "status": "incompatible",
            "reasons": [f"unsupported_scientific_objective:{requested}"],
            "requested_objective": requested,
            "candidate_objective": None,
        }
    calculation = (
        candidate_record.get("calculation")
        if isinstance(candidate_record.get("calculation"), dict)
        else {}
    )
    candidate_value = candidate_record.get("scientific_objective")
    if candidate_value is None:
        candidate_value = calculation.get("scientific_objective")
    candidate = _normalise_objective(candidate_value)
    if candidate is None:
        return {
            "status": "insufficient_metadata",
            "reasons": ["missing_scientific_objective"],
            "requested_objective": requested,
            "candidate_objective": None,
        }
    if candidate != requested:
        return {
            "status": "incompatible",
            "reasons": ["scientific_objective_mismatch"],
            "requested_objective": requested,
            "candidate_objective": candidate,
        }
    return {
        "status": "compatible",
        "reasons": [],
        "requested_objective": requested,
        "candidate_objective": candidate,
    }


def evaluate_accuracy_compatibility(
    candidate_record: Dict[str, Any],
    requested_accuracy_profile: Any,
    *,
    requested_scientific_objective: Any = None,
    require_quantitative_evidence: bool = False,
) -> Dict[str, Any]:
    """Require source convergence evidence at least as strict as the target profile."""

    if requested_accuracy_profile in (None, "", {}):
        if require_quantitative_evidence:
            return {
                "status": "insufficient_metadata",
                "reasons": ["missing_requested_accuracy_profile"],
                "matched_fields": [],
            }
        return {"status": "not_requested", "reasons": [], "matched_fields": []}
    requested = (
        {"tier": requested_accuracy_profile}
        if isinstance(requested_accuracy_profile, str)
        else requested_accuracy_profile
    )
    requested = requested if isinstance(requested, dict) else {}
    calculation = (
        candidate_record.get("calculation")
        if isinstance(candidate_record.get("calculation"), dict)
        else {}
    )
    candidate = candidate_record.get("accuracy_profile")
    if candidate is None:
        candidate = calculation.get("accuracy_profile")
    candidate = {"tier": candidate} if isinstance(candidate, str) else candidate
    candidate = candidate if isinstance(candidate, dict) else {}

    reasons: List[str] = []
    matched_fields: List[str] = []
    requested_objective = _normalise_objective(requested_scientific_objective)
    required_tolerance_field = _OBJECTIVE_TOLERANCE_FIELD.get(requested_objective or "")
    if require_quantitative_evidence and required_tolerance_field:
        if _safe_nonnegative_float(requested.get(required_tolerance_field)) is None:
            reasons.append(f"missing_requested_accuracy_evidence:{required_tolerance_field}")
    requested_tier = _normalise_token(requested.get("tier"))
    if requested_tier:
        candidate_tier = _normalise_token(candidate.get("tier"))
        if candidate_tier not in _ACCURACY_TIER_RANK:
            reasons.append("missing_accuracy_tier")
        elif requested_tier not in _ACCURACY_TIER_RANK:
            reasons.append("unknown_requested_accuracy_tier")
        elif _ACCURACY_TIER_RANK[candidate_tier] < _ACCURACY_TIER_RANK[requested_tier]:
            reasons.append("accuracy_tier_insufficient")
        else:
            matched_fields.append("tier")

    requested_verification = _normalise_token(requested.get("verification_status"))
    if requested_verification == "verified":
        candidate_verification = _normalise_token(candidate.get("verification_status"))
        if candidate_verification is None:
            reasons.append("missing_accuracy_verification_status")
        elif candidate_verification != "verified":
            reasons.append("accuracy_evidence_unverified")
        else:
            matched_fields.append("verification_status")

    for field_name in _ACCURACY_TOLERANCE_FIELDS:
        requested_tolerance = _safe_nonnegative_float(requested.get(field_name))
        if requested_tolerance is None:
            continue
        candidate_tolerance = _safe_nonnegative_float(candidate.get(field_name))
        if candidate_tolerance is None:
            reasons.append(f"missing_accuracy_evidence:{field_name}")
        elif candidate_tolerance > requested_tolerance:
            reasons.append(f"accuracy_tolerance_insufficient:{field_name}")
        else:
            matched_fields.append(field_name)

    mismatch = any(
        reason == "accuracy_tier_insufficient"
        or reason == "accuracy_evidence_unverified"
        or reason == "unknown_requested_accuracy_tier"
        or reason.startswith("accuracy_tolerance_insufficient:")
        for reason in reasons
    )
    status = "incompatible" if mismatch else ("insufficient_metadata" if reasons else "compatible")
    return {
        "status": status,
        "reasons": reasons,
        "matched_fields": sorted(set(matched_fields)),
        "requested_profile": requested,
        "candidate_profile": candidate or None,
    }


def _integer_ratio(left: Optional[int], right: Optional[int]) -> Optional[int]:
    if left is None or right is None or left <= 0 or right <= 0:
        return None
    larger = max(int(left), int(right))
    smaller = min(int(left), int(right))
    if smaller <= 0 or larger % smaller != 0:
        return None
    return int(larger // smaller)


def _reduced_species_ratio(descriptors: Dict[str, Any]) -> Optional[Tuple[Tuple[str, int], ...]]:
    counts = descriptors.get("canonical_species_counts")
    if not isinstance(counts, dict) or not counts:
        counts = descriptors.get("species_counts")
    if not isinstance(counts, dict) or not counts:
        return None
    parsed: Dict[str, int] = {}
    for species, value in counts.items():
        count = _safe_int(value)
        if count is None or count <= 0:
            return None
        parsed[str(species)] = count
    divisor = 0
    for count in parsed.values():
        divisor = math.gcd(divisor, count)
    if divisor <= 0:
        return None
    return tuple(sorted((species, count // divisor) for species, count in parsed.items()))


def _reciprocal_vector_norms(cell: Sequence[Sequence[float]]) -> List[float]:
    if len(cell) != 3 or any(len(vector) != 3 for vector in cell):
        raise ValueError("cell must be a 3x3 sequence of lattice vectors")
    vectors = [tuple(float(value) for value in vector) for vector in cell]

    def cross(left: Sequence[float], right: Sequence[float]) -> Tuple[float, float, float]:
        return (
            left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0],
        )

    def dot(left: Sequence[float], right: Sequence[float]) -> float:
        return sum(x * y for x, y in zip(left, right))

    volume = abs(dot(vectors[0], cross(vectors[1], vectors[2])))
    if volume <= 0:
        raise ValueError("cell volume must be positive")
    reciprocal = (
        cross(vectors[1], vectors[2]),
        cross(vectors[2], vectors[0]),
        cross(vectors[0], vectors[1]),
    )
    return [
        2.0 * math.pi * math.sqrt(dot(vector, vector)) / volume
        for vector in reciprocal
    ]


def derive_kgrid_from_reciprocal_spacing(
    *,
    source_cell: Sequence[Sequence[float]],
    source_kgrid: Sequence[int],
    target_cell: Sequence[Sequence[float]],
    periodic_axes: Sequence[int] = (0, 1, 2),
) -> Dict[str, Any]:
    """Derive a target mesh that approximately preserves per-axis reciprocal spacing.

    This is a representation fallback, not property-specific convergence proof.
    Non-periodic axes are fixed to one. Nearest-integer rounding avoids systematic
    over-sampling when primitive and conventional reciprocal bases differ slightly.
    """

    if len(source_kgrid) != 3:
        raise ValueError("source_kgrid must contain exactly three integers")
    parsed_source_kgrid = [_safe_int(value) for value in source_kgrid]
    if any(value is None or value <= 0 for value in parsed_source_kgrid):
        raise ValueError("source_kgrid values must be positive integers")
    axes = {int(axis) for axis in periodic_axes}
    if not axes or not axes.issubset({0, 1, 2}):
        raise ValueError("periodic_axes must be a non-empty subset of (0, 1, 2)")
    source_norms = _reciprocal_vector_norms(source_cell)
    target_norms = _reciprocal_vector_norms(target_cell)
    source_spacing = [
        source_norms[index] / int(parsed_source_kgrid[index])
        for index in range(3)
    ]
    target_kgrid = [1, 1, 1]
    for index in axes:
        target_kgrid[index] = max(
            1,
            int(math.floor(target_norms[index] / source_spacing[index] + 0.5)),
        )
    target_spacing = [
        target_norms[index] / target_kgrid[index]
        for index in range(3)
    ]
    relative_errors = [
        abs(target_spacing[index] - source_spacing[index]) / source_spacing[index]
        for index in axes
    ]
    return {
        "kgrid": target_kgrid,
        "source_reciprocal_spacings_Ainv": source_spacing,
        "target_reciprocal_spacings_Ainv": target_spacing,
        "max_periodic_spacing_relative_error": max(relative_errors),
        "status": "derived_initial_value_requires_convergence_check",
    }


def _extract_workflow_context_score(
    candidate_context: Any,
    request_context: Any,
) -> float:
    candidate = candidate_context if isinstance(candidate_context, dict) else {}
    requested = request_context if isinstance(request_context, dict) else {}
    if not candidate or not requested:
        return 0.0

    shared_fields: List[str] = []
    matched_fields: List[str] = []
    for field_name in ("flowcode_id", "scenario_id", "analyser_id", "workflow_kind"):
        candidate_value = str(candidate.get(field_name) or "").strip().lower()
        requested_value = str(requested.get(field_name) or "").strip().lower()
        if not candidate_value or not requested_value:
            continue
        shared_fields.append(field_name)
        if candidate_value == requested_value:
            matched_fields.append(field_name)
    if not shared_fields:
        return 0.0
    return round(len(matched_fields) / len(shared_fields), 6)


def _has_workflow_context(context: Any) -> bool:
    payload = context if isinstance(context, dict) else {}
    return any(
        str(payload.get(field_name) or "").strip()
        for field_name in ("flowcode_id", "scenario_id", "analyser_id", "workflow_kind")
    )


def _is_widget_leaf(value: Any) -> bool:
    return bool(isinstance(value, dict) and "value" in value and "type" in value)


def _iter_widget_leaf_entries(
    widgets: Any,
    *,
    prefix: Optional[List[str]] = None,
) -> List[Tuple[List[str], Dict[str, Any]]]:
    if not isinstance(widgets, dict):
        return []
    lineage = list(prefix or [])
    entries: List[Tuple[List[str], Dict[str, Any]]] = []
    for key, value in widgets.items():
        if _is_widget_leaf(value):
            entries.append((lineage + [str(key)], value))
            continue
        if isinstance(value, dict):
            entries.extend(_iter_widget_leaf_entries(value, prefix=lineage + [str(key)]))
    return entries


def _build_widget_value_map(
    flow_data: Dict[str, Any],
    *,
    target_module_id: Optional[str] = None,
    target_node_id: Optional[str] = None,
) -> Dict[str, Any]:
    drawflow = flow_data.get("drawflow") if isinstance(flow_data, dict) else {}
    if not isinstance(drawflow, dict):
        return {}
    values: Dict[str, Any] = {}
    for module_id, module_entry in drawflow.items():
        if target_module_id and str(module_id) != str(target_module_id):
            continue
        node_map = module_entry.get("data") if isinstance(module_entry, dict) else {}
        if not isinstance(node_map, dict):
            continue
        for node_id, node_entry in node_map.items():
            if target_node_id and str(node_id) != str(target_node_id):
                continue
            widgets = node_entry.get("_widgets") if isinstance(node_entry, dict) else {}
            for segments, leaf in _iter_widget_leaf_entries(widgets):
                field_name = str(segments[-1] if segments else "").strip()
                if field_name and field_name not in values:
                    values[field_name] = leaf.get("value") if isinstance(leaf, dict) else None
    return values


def classify_autofill_candidate_relation(
    *,
    structure_payload: Dict[str, Any],
    candidate_record: Dict[str, Any],
    requested_workflow_context: Dict[str, Any],
) -> Dict[str, Any]:
    query_descriptors = (
        structure_payload.get("descriptors")
        if isinstance(structure_payload.get("descriptors"), dict)
        else {}
    )
    candidate_structure = (
        candidate_record.get("structure")
        if isinstance(candidate_record.get("structure"), dict)
        else {}
    )
    candidate_descriptors = (
        candidate_structure.get("descriptors")
        if isinstance(candidate_structure.get("descriptors"), dict)
        else {}
    )

    query_formula = str(
        query_descriptors.get("reduced_formula") or structure_payload.get("formula") or ""
    ).strip()
    candidate_formula = str(
        candidate_descriptors.get("reduced_formula") or candidate_structure.get("formula") or ""
    ).strip()
    query_species_ratio = _reduced_species_ratio(query_descriptors)
    candidate_species_ratio = _reduced_species_ratio(candidate_descriptors)
    if query_species_ratio is not None and candidate_species_ratio is not None:
        same_formula = query_species_ratio == candidate_species_ratio
    else:
        same_formula = bool(query_formula and candidate_formula and query_formula == candidate_formula)

    query_spacegroup = query_descriptors.get("spacegroup_number")
    candidate_spacegroup = candidate_descriptors.get("spacegroup_number")
    spacegroup_metadata_complete = (
        query_spacegroup is not None and candidate_spacegroup is not None
    )
    same_spacegroup = (
        same_formula
        and query_spacegroup is not None
        and candidate_spacegroup is not None
        and int(query_spacegroup) == int(candidate_spacegroup)
    )
    spacegroup_mismatch = (
        same_formula
        and query_spacegroup is not None
        and candidate_spacegroup is not None
        and int(query_spacegroup) != int(candidate_spacegroup)
    )

    query_atom_count = _safe_int(query_descriptors.get("atom_count"))
    candidate_atom_count = _safe_int(candidate_descriptors.get("atom_count"))
    query_primitive_atom_count = _safe_int(query_descriptors.get("primitive_atom_count"))
    candidate_primitive_atom_count = _safe_int(candidate_descriptors.get("primitive_atom_count"))
    representation_changed = bool(
        same_formula
        and query_atom_count is not None
        and candidate_atom_count is not None
        and query_atom_count != candidate_atom_count
    )
    representation_relation = "unknown_representation_shift"
    if same_formula:
        if (
            query_atom_count is not None
            and candidate_atom_count is not None
            and query_atom_count == candidate_atom_count
        ):
            # An explicit symmetry disagreement is not converted into an
            # equivalence decision through a global volume-ratio cutoff. If
            # symmetry metadata is absent, equal reduced composition and atom
            # count retain the legacy same-representation fallback.
            representation_relation = (
                "same_representation"
                if same_spacegroup
                else "unknown_representation_shift"
            )
        elif representation_changed:
            atom_count_ratio = _integer_ratio(query_atom_count, candidate_atom_count)
            primitive_counts_match = bool(
                query_primitive_atom_count is not None
                and candidate_primitive_atom_count is not None
                and query_primitive_atom_count == candidate_primitive_atom_count
            )
            if primitive_counts_match and atom_count_ratio is not None and atom_count_ratio > 1:
                representation_relation = "primitive_conventional_shift"
            elif atom_count_ratio is not None and atom_count_ratio > 1:
                representation_relation = "cell_multiplicity_change"

    candidate_workflow_context = (
        candidate_record.get("workflow_context")
        if isinstance(candidate_record.get("workflow_context"), dict)
        else {}
    )
    workflow_match_score = _extract_workflow_context_score(
        candidate_workflow_context,
        requested_workflow_context,
    )
    shared_workflow_identifiers = [
        field_name
        for field_name in ("flowcode_id", "scenario_id", "analyser_id")
        if str(candidate_workflow_context.get(field_name) or "").strip()
        and str(requested_workflow_context.get(field_name) or "").strip()
    ]
    candidate_has_workflow_context = _has_workflow_context(candidate_workflow_context)
    request_has_workflow_context = _has_workflow_context(requested_workflow_context)
    any_shared_identifier_match = bool(shared_workflow_identifiers) and any(
            str(candidate_workflow_context.get(field_name) or "").strip().lower()
            == str(requested_workflow_context.get(field_name) or "").strip().lower()
            for field_name in shared_workflow_identifiers
    )
    if not request_has_workflow_context:
        workflow_context_status = "not_requested"
    elif not candidate_has_workflow_context or not shared_workflow_identifiers:
        workflow_context_status = "insufficient_metadata"
    elif any_shared_identifier_match:
        workflow_context_status = "compatible"
    else:
        workflow_context_status = "incompatible"
    workflow_mismatch = workflow_context_status == "incompatible"

    return {
        "same_formula": same_formula,
        "same_spacegroup": same_spacegroup,
        "spacegroup_metadata_complete": spacegroup_metadata_complete,
        "spacegroup_mismatch": spacegroup_mismatch,
        "representation_changed": representation_changed,
        "representation_relation": representation_relation,
        "workflow_match_score": workflow_match_score,
        "shared_workflow_identifiers": shared_workflow_identifiers,
        "workflow_context_status": workflow_context_status,
        "workflow_mismatch": workflow_mismatch,
    }


def build_parameter_bundle(record: Dict[str, Any]) -> Dict[str, Any]:
    calculation = record.get("calculation") if isinstance(record.get("calculation"), dict) else {}
    return {
        "xc_functional": calculation.get("xc_functional"),
        "ecutwfc_Ry": calculation.get("ecutwfc_Ry"),
        "ecutrho_Ry": calculation.get("ecutrho_Ry"),
        "smearing": calculation.get("smearing"),
        "degauss_Ry": calculation.get("degauss_Ry"),
        "occupation_strategy": calculation.get("occupation_strategy")
        or calculation.get("occupations"),
        "kgrid": calculation.get("kgrid"),
    }


def evaluate_autofill_candidate_quality(
    record: Dict[str, Any],
    *,
    requested_method_signature: Optional[Dict[str, Any]] = None,
    requested_scientific_objective: Any = None,
    requested_accuracy_profile: Any = None,
    require_compatibility_metadata: bool = False,
) -> Dict[str, Any]:
    reasons: List[str] = []
    diagnostics: List[str] = []
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    calculation = record.get("calculation") if isinstance(record.get("calculation"), dict) else {}
    quality = record.get("quality") if isinstance(record.get("quality"), dict) else {}

    if result.get("converged") is False:
        reasons.append("nonconverged_source")

    ecutwfc = _safe_float(calculation.get("ecutwfc_Ry"))
    ecutrho = _safe_float(calculation.get("ecutrho_Ry"))
    cutoff_ratio = (
        ecutrho / ecutwfc
        if ecutwfc is not None and ecutwfc > 0 and ecutrho is not None
        else None
    )
    warning_count = _safe_int(record.get("warning_count")) or 0

    fatal_warnings = record.get("fatal_warnings")
    if fatal_warnings is None:
        fatal_warnings = quality.get("fatal_warnings")
    if fatal_warnings not in (None, False, "", [], (), {}):
        reasons.append("fatal_parser_warning")

    method_compatibility = evaluate_method_compatibility(
        record,
        requested_method_signature,
    )
    objective_compatibility = evaluate_objective_compatibility(
        record,
        requested_scientific_objective,
    )
    accuracy_compatibility = evaluate_accuracy_compatibility(
        record,
        requested_accuracy_profile,
        requested_scientific_objective=requested_scientific_objective,
        require_quantitative_evidence=require_compatibility_metadata,
    )
    for compatibility in (method_compatibility, objective_compatibility, accuracy_compatibility):
        status = str(compatibility.get("status") or "")
        if status == "incompatible" or (
            require_compatibility_metadata and status == "insufficient_metadata"
        ):
            reasons.extend(str(reason) for reason in compatibility.get("reasons") or [])

    return {
        "status": "fail" if reasons else "pass",
        "reasons": list(dict.fromkeys(reasons)),
        "method_compatibility": method_compatibility,
        "objective_compatibility": objective_compatibility,
        "accuracy_compatibility": accuracy_compatibility,
        "diagnostics": diagnostics,
        "diagnostic_values": {
            "ecutrho_to_ecutwfc": cutoff_ratio,
            "untyped_warning_count": warning_count,
        },
    }


def infer_autofill_mask_reasons(
    *,
    structure_payload: Dict[str, Any],
    candidate_record: Dict[str, Any],
    requested_workflow_context: Dict[str, Any],
    requested_method_signature: Optional[Dict[str, Any]] = None,
    requested_scientific_objective: Any = None,
    requested_accuracy_profile: Any = None,
    require_compatibility_metadata: bool = False,
) -> Dict[str, str]:
    reasons: Dict[str, str] = {}
    relation = classify_autofill_candidate_relation(
        structure_payload=structure_payload,
        candidate_record=candidate_record,
        requested_workflow_context=requested_workflow_context,
    )
    representation_relation = str(relation.get("representation_relation") or "").strip().lower()
    if representation_relation and representation_relation != "same_representation":
        for bundle_key, transfer_class in _AUTOFILL_BUNDLE_TRANSFER_CLASSES.items():
            if transfer_class == "representation_derived" or (
                representation_relation == "unknown_representation_shift"
                and transfer_class == "workflow_sensitive"
            ):
                reasons[bundle_key] = "cell_representation_changed"

    workflow_status = str(relation.get("workflow_context_status") or "")
    if bool(relation.get("workflow_mismatch")) or (
        require_compatibility_metadata and workflow_status == "insufficient_metadata"
    ):
        for bundle_key, transfer_class in _AUTOFILL_BUNDLE_TRANSFER_CLASSES.items():
            if transfer_class in {"representation_derived", "workflow_sensitive"}:
                reasons.setdefault(bundle_key, "workflow_context_sensitive")

    method_compatibility = evaluate_method_compatibility(
        candidate_record,
        requested_method_signature,
    )
    method_status = str(method_compatibility.get("status") or "")
    if method_status == "incompatible" or (
        require_compatibility_metadata and method_status == "insufficient_metadata"
    ):
        for bundle_key in _AUTOFILL_BUNDLE_TRANSFER_CLASSES:
            reasons[bundle_key] = "method_signature_incompatible"
    elif requested_method_signature:
        # Method-defining choices belong to the target declaration. A matching
        # precedent validates but does not author the target's XC choice.
        reasons["xc_functional"] = "target_method_declared"

    objective_compatibility = evaluate_objective_compatibility(
        candidate_record,
        requested_scientific_objective,
    )
    objective_status = str(objective_compatibility.get("status") or "")
    if objective_status == "incompatible" or (
        require_compatibility_metadata and objective_status == "insufficient_metadata"
    ):
        for bundle_key in (
            "ecutwfc_Ry",
            "ecutrho_Ry",
            "kgrid",
            "smearing",
            "degauss_Ry",
            "occupation_strategy",
        ):
            reasons.setdefault(bundle_key, "scientific_objective_incompatible")

    accuracy_compatibility = evaluate_accuracy_compatibility(
        candidate_record,
        requested_accuracy_profile,
        requested_scientific_objective=requested_scientific_objective,
        require_quantitative_evidence=require_compatibility_metadata,
    )
    accuracy_status = str(accuracy_compatibility.get("status") or "")
    if accuracy_status == "incompatible" or (
        require_compatibility_metadata and accuracy_status == "insufficient_metadata"
    ):
        for bundle_key in (
            "ecutwfc_Ry",
            "ecutrho_Ry",
            "kgrid",
            "smearing",
            "degauss_Ry",
            "occupation_strategy",
        ):
            reasons[bundle_key] = "accuracy_profile_incompatible"
    return reasons


def apply_autofill_masking(
    flow_data: Dict[str, Any],
    *,
    plan: Dict[str, Any],
    masked_bundle_reasons: Dict[str, str],
) -> Dict[str, Any]:
    target = plan.get("target") if isinstance(plan.get("target"), dict) else None
    target_module_id = str(target.get("module_id") or "").strip() if isinstance(target, dict) else None
    target_node_id = str(target.get("node_id") or "").strip() if isinstance(target, dict) else None
    widget_values = _build_widget_value_map(
        flow_data,
        target_module_id=target_module_id,
        target_node_id=target_node_id,
    )

    applied_updates: List[Dict[str, Any]] = []
    withheld_fields: List[str] = []
    withheld_reasons: Dict[str, str] = {}
    for update in plan.get("widget_updates") or []:
        bundle_key = str(update.get("bundleKey") or "").strip()
        widget_field = str(update.get("widgetField") or "").strip()
        if bundle_key and bundle_key in masked_bundle_reasons and widget_field:
            withheld_fields.append(widget_field)
            withheld_reasons[widget_field] = masked_bundle_reasons[bundle_key]
            continue
        applied_updates.append(update)

    retained_existing_fields: List[str] = []
    manual_review_fields: List[str] = []
    for field_name in withheld_fields:
        value = widget_values.get(field_name)
        if value not in (None, ""):
            retained_existing_fields.append(field_name)
        else:
            manual_review_fields.append(field_name)

    matched_parameters = sorted(
        {
            str(update.get("widgetField") or "")
            for update in applied_updates
            if str(update.get("widgetField") or "").strip()
        }
    )
    matched_bundle_keys = sorted(
        {
            str(update.get("bundleKey") or "")
            for update in applied_updates
            if str(update.get("bundleKey") or "").strip()
        }
    )
    transfer_mode = "full"
    if withheld_fields and applied_updates:
        transfer_mode = "partial"
    elif withheld_fields and not applied_updates:
        transfer_mode = "abstain"

    return {
        "target": target,
        "widget_updates": applied_updates,
        "applied_updates": applied_updates,
        "matched_parameters": matched_parameters,
        "matched_bundle_keys": matched_bundle_keys,
        "withheld_fields": sorted(set(withheld_fields)),
        "withheld_reasons": withheld_reasons,
        "retained_existing_fields": sorted(set(retained_existing_fields)),
        "manual_review_fields": sorted(set(manual_review_fields)),
        "transfer_mode": transfer_mode,
    }


def build_autofill_abstain_payload(
    flow_data: Dict[str, Any],
    *,
    quality_reasons: Sequence[str],
    selection_reason: str = "quality_guardrail_abstain",
) -> Dict[str, Any]:
    widget_values = _build_widget_value_map(flow_data)
    withheld_fields = sorted(widget_values.keys())
    retained_existing_fields = sorted(
        [field for field, value in widget_values.items() if value not in (None, "")]
    )
    manual_review_fields = sorted(
        [field for field, value in widget_values.items() if value in (None, "")]
    )
    return {
        "success": True,
        "source": None,
        "parameter_bundle": {},
        "target": None,
        "matched_parameters": [],
        "matched_bundle_keys": [],
        "widget_updates": [],
        "applied_updates": [],
        "withheld_fields": withheld_fields,
        "withheld_reasons": {field_name: "no_safe_precedent" for field_name in withheld_fields},
        "retained_existing_fields": retained_existing_fields,
        "manual_review_fields": manual_review_fields,
        "selection_reason": selection_reason,
        "transfer_mode": "abstain",
        "applicability_score": 0.0,
        "workflow_match_score": 0.0,
        "quality_guardrail": {
            "status": "fail",
            "reasons": [str(item) for item in quality_reasons if str(item).strip()],
        },
    }


def build_flow_autofill_plan(
    flow_data: Dict[str, Any],
    parameter_bundle: Dict[str, Any],
    *,
    target_module_id: Optional[str] = None,
    target_node_id: Optional[str] = None,
) -> Dict[str, Any]:
    drawflow = flow_data.get("drawflow") if isinstance(flow_data, dict) else {}
    if not isinstance(drawflow, dict):
        raise ValueError("flow_data.drawflow has an invalid format.")

    node_candidates: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

    def register_update(
        module_id: str,
        node_id: str,
        segments: List[str],
        value: Any,
        *,
        bundle_key: Optional[str] = None,
    ) -> None:
        if len(segments) < 1:
            return
        widget_field = str(segments[-1])
        widget_group = "/".join(str(part) for part in segments[:-1])
        path = f"drawflow.{module_id}.data.{node_id}._widgets.{'.'.join(segments)}.value"
        node_candidates.setdefault((module_id, node_id), []).append(
            {
                "moduleId": module_id,
                "nodeId": node_id,
                "widgetGroup": widget_group or "Widgets",
                "widgetField": widget_field,
                "fieldKey": widget_field,
                "property": "value",
                "value": value,
                "path": path,
                "bundleKey": str(bundle_key or "").strip() or None,
            }
        )

    for module_id, module_entry in drawflow.items():
        node_map = module_entry.get("data") if isinstance(module_entry, dict) else {}
        if not isinstance(node_map, dict):
            continue
        for node_id, node_entry in node_map.items():
            if target_module_id and str(module_id) != str(target_module_id):
                continue
            if target_node_id and str(node_id) != str(target_node_id):
                continue
            widgets = node_entry.get("_widgets") if isinstance(node_entry, dict) else {}
            leaf_entries = _iter_widget_leaf_entries(widgets)
            for segments, _meta in leaf_entries:
                group_lower = str(segments[0] if segments else "").strip().lower()
                field_lower = str(segments[-1] if segments else "").strip().lower()
                for spec in _AUTOFILL_FIELD_SPECS:
                    if group_lower not in spec["group_names"] or field_lower not in spec["field_names"]:
                        continue
                    value = parameter_bundle.get(spec["bundle_key"])
                    if value not in (None, ""):
                        register_update(
                            str(module_id),
                            str(node_id),
                            segments,
                            value,
                            bundle_key=str(spec["bundle_key"]),
                        )
            kgrid = parameter_bundle.get("kgrid")
            if isinstance(kgrid, list) and len(kgrid) >= 3:
                for segments, _meta in leaf_entries:
                    group_lower = str(segments[0] if segments else "").strip().lower()
                    field_lower = str(segments[-1] if segments else "").strip().lower()
                    if group_lower not in {"k_points_automatic", "kgrid_monkhorst_pack"}:
                        continue
                    if field_lower == "nk1":
                        register_update(str(module_id), str(node_id), segments, kgrid[0], bundle_key="kgrid")
                    elif field_lower == "nk2":
                        register_update(str(module_id), str(node_id), segments, kgrid[1], bundle_key="kgrid")
                    elif field_lower == "nk3":
                        register_update(str(module_id), str(node_id), segments, kgrid[2], bundle_key="kgrid")

    if not node_candidates:
        return {"target": None, "widget_updates": [], "matched_parameters": []}

    chosen_key = sorted(
        node_candidates.keys(),
        key=lambda item: (-len(node_candidates[item]), str(item[0]), str(item[1])),
    )[0]
    chosen_updates = node_candidates.get(chosen_key) or []
    matched_parameters = sorted(
        {
            str(update.get("widgetField") or "")
            for update in chosen_updates
            if str(update.get("widgetField") or "").strip()
        }
    )
    matched_bundle_keys = sorted(
        {
            str(update.get("bundleKey") or "")
            for update in chosen_updates
            if str(update.get("bundleKey") or "").strip()
        }
    )
    return {
        "target": {"module_id": chosen_key[0], "node_id": chosen_key[1]},
        "widget_updates": chosen_updates,
        "matched_parameters": matched_parameters,
        "matched_bundle_keys": matched_bundle_keys,
    }


def score_parameter_bundle_applicability(
    parameter_bundle: Dict[str, Any],
    plan: Dict[str, Any],
) -> float:
    available_keys = sorted(
        [key for key, value in (parameter_bundle or {}).items() if value not in (None, "", [])]
    )
    if not available_keys:
        return 0.0
    matched_bundle_keys = {
        str(item) for item in (plan.get("matched_bundle_keys") or []) if str(item).strip()
    }
    if not matched_bundle_keys:
        return 0.0
    matched = len([key for key in available_keys if key in matched_bundle_keys])
    return max(0.0, min(float(matched) / float(len(available_keys)), 1.0))
