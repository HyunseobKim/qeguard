from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

_AUTOFILL_FIELD_SPECS = (
    {
        "bundle_key": "xc_functional",
        "transfer_class": "representation_invariant",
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
)
_AUTOFILL_BUNDLE_TRANSFER_CLASSES = {
    str(spec["bundle_key"]): str(spec.get("transfer_class") or "representation_invariant")
    for spec in _AUTOFILL_FIELD_SPECS
}
_AUTOFILL_BUNDLE_TRANSFER_CLASSES["kgrid"] = "representation_derived"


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
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _integer_ratio(left: Optional[int], right: Optional[int]) -> Optional[int]:
    if left is None or right is None or left <= 0 or right <= 0:
        return None
    larger = max(int(left), int(right))
    smaller = min(int(left), int(right))
    if smaller <= 0 or larger % smaller != 0:
        return None
    return int(larger // smaller)


def _extract_workflow_context_score(
    candidate_context: Any,
    request_context: Any,
) -> float:
    candidate = candidate_context if isinstance(candidate_context, dict) else {}
    requested = request_context if isinstance(request_context, dict) else {}
    if not candidate or not requested:
        return 0.0

    score = 0.0
    weighted_fields = (
        ("flowcode_id", 0.2),
        ("scenario_id", 0.18),
        ("analyser_id", 0.14),
        ("workflow_kind", 0.08),
    )
    for field_name, weight in weighted_fields:
        candidate_value = str(candidate.get(field_name) or "").strip().lower()
        requested_value = str(requested.get(field_name) or "").strip().lower()
        if candidate_value and requested_value and candidate_value == requested_value:
            score += weight
    return round(min(score, 0.6), 6)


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
    same_formula = bool(query_formula and candidate_formula and query_formula == candidate_formula)

    query_spacegroup = query_descriptors.get("spacegroup_number")
    candidate_spacegroup = candidate_descriptors.get("spacegroup_number")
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
    query_primitive_volume = _safe_float(query_descriptors.get("primitive_volume_per_atom_bohr3"))
    candidate_primitive_volume = _safe_float(
        candidate_descriptors.get("primitive_volume_per_atom_bohr3")
    )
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
            volume_ratio = None
            if (
                query_primitive_volume is not None
                and candidate_primitive_volume is not None
                and query_primitive_volume > 0
                and candidate_primitive_volume > 0
            ):
                larger = max(query_primitive_volume, candidate_primitive_volume)
                smaller = min(query_primitive_volume, candidate_primitive_volume)
                volume_ratio = larger / smaller if smaller > 0 else None
            if not same_spacegroup and volume_ratio is not None and volume_ratio >= 1.5:
                representation_relation = "unknown_representation_shift"
            else:
                representation_relation = "same_representation"
        elif representation_changed:
            atom_count_ratio = _integer_ratio(query_atom_count, candidate_atom_count)
            primitive_counts_match = bool(
                query_primitive_atom_count is not None
                and candidate_primitive_atom_count is not None
                and query_primitive_atom_count == candidate_primitive_atom_count
            )
            if primitive_counts_match and atom_count_ratio == 2:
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
    workflow_mismatch = (
        _has_workflow_context(candidate_workflow_context)
        and _has_workflow_context(requested_workflow_context)
        and workflow_match_score < 0.2
    )

    return {
        "same_formula": same_formula,
        "same_spacegroup": same_spacegroup,
        "spacegroup_mismatch": spacegroup_mismatch,
        "representation_changed": representation_changed,
        "representation_relation": representation_relation,
        "workflow_match_score": workflow_match_score,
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
        "kgrid": calculation.get("kgrid"),
    }


def evaluate_autofill_candidate_quality(record: Dict[str, Any]) -> Dict[str, Any]:
    reasons: List[str] = []
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    calculation = record.get("calculation") if isinstance(record.get("calculation"), dict) else {}
    quality = record.get("quality") if isinstance(record.get("quality"), dict) else {}

    if result.get("converged") is False:
        reasons.append("nonconverged_source")

    ecutwfc = _safe_float(calculation.get("ecutwfc_Ry"))
    ecutrho = _safe_float(calculation.get("ecutrho_Ry"))
    if ecutwfc is not None and ecutwfc > 0 and ecutrho is not None:
        ratio = ecutrho / ecutwfc
        if ratio < 3.0:
            reasons.append("unsafe_cutoff_ratio")

    warning_count = int(record.get("warning_count") or 0)
    if warning_count >= 12:
        reasons.append("warning_burden_too_high")

    reliability = str(quality.get("reliability") or "").strip().lower()
    if reliability == "low":
        reasons.append("low_reliability_source")

    return {"status": "fail" if reasons else "pass", "reasons": reasons}


def infer_autofill_mask_reasons(
    *,
    structure_payload: Dict[str, Any],
    candidate_record: Dict[str, Any],
    requested_workflow_context: Dict[str, Any],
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
            if transfer_class in {"representation_derived", "workflow_sensitive"}:
                reasons[bundle_key] = "cell_representation_changed"

    if bool(relation.get("workflow_mismatch")):
        for bundle_key, transfer_class in _AUTOFILL_BUNDLE_TRANSFER_CLASSES.items():
            if transfer_class in {"representation_derived", "workflow_sensitive"}:
                reasons.setdefault(bundle_key, "workflow_context_sensitive")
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
