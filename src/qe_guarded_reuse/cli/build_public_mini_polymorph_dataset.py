import argparse
import json
import os
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ase import Atoms

from qe_guarded_reuse.parsing import build_summary


def _parse_csv_tokens(raw: Optional[str]) -> List[str]:
    return [token.strip() for token in str(raw or "").split(",") if token.strip()]


def _normalize_formula_filter(values: Sequence[str]) -> Optional[set[str]]:
    normalized = {str(value).strip() for value in values if str(value).strip()}
    return normalized or None


def _safe_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_vector3(value: Any) -> Optional[List[float]]:
    if not isinstance(value, list) or len(value) < 3:
        return None
    out: List[float] = []
    for item in value[:3]:
        parsed = _safe_float(item)
        if parsed is None:
            return None
        out.append(float(parsed))
    return out


def _coerce_cell(value: Any) -> Optional[List[List[float]]]:
    if not isinstance(value, list) or len(value) != 3:
        return None
    rows: List[List[float]] = []
    for row in value:
        parsed = _coerce_vector3(row)
        if parsed is None:
            return None
        rows.append(parsed)
    return rows


def _normalize_symbol(symbol: Any) -> str:
    return str(symbol or "").strip()


def _build_formula_from_symbols(symbols: Sequence[str]) -> str:
    counts: Dict[str, int] = {}
    for symbol in symbols:
        normalized = _normalize_symbol(symbol)
        if not normalized:
            continue
        counts[normalized] = int(counts.get(normalized, 0)) + 1
    return "".join(
        f"{symbol}{count if count > 1 else ''}"
        for symbol, count in sorted(counts.items(), key=lambda item: item[0])
    )


def _extract_symbol_from_species_entry(entry: Any) -> str:
    if isinstance(entry, str):
        return _normalize_symbol(entry)
    if isinstance(entry, dict):
        element = entry.get("element")
        if element is not None:
            return _normalize_symbol(element)
    return ""


def _extract_symbol_from_site(site: Dict[str, Any]) -> str:
    species = site.get("species")
    if isinstance(species, list):
        for item in species:
            symbol = _extract_symbol_from_species_entry(item)
            if symbol:
                return symbol
    label = _normalize_symbol(site.get("label"))
    if label:
        return label
    species_string = _normalize_symbol(site.get("species_string"))
    if species_string:
        return species_string
    return ""


def _extract_atoms_from_conventional_cell(structure: Dict[str, Any]) -> Optional[Atoms]:
    lattice = structure.get("lattice")
    if not isinstance(lattice, dict):
        return None
    cell = _coerce_cell(lattice.get("matrix"))
    sites = structure.get("sites")
    if cell is None or not isinstance(sites, list) or not sites:
        return None

    positions: List[List[float]] = []
    symbols: List[str] = []
    for site in sites:
        if not isinstance(site, dict):
            return None
        xyz = _coerce_vector3(site.get("xyz"))
        symbol = _extract_symbol_from_site(site)
        if xyz is None or not symbol:
            return None
        positions.append(xyz)
        symbols.append(symbol)

    try:
        return Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True)
    except Exception:
        return None


def _extract_atoms_from_record(record: Dict[str, Any]) -> Optional[Atoms]:
    structure = record.get("structure")
    if not isinstance(structure, dict):
        structure = record.get("atoms")
    if not isinstance(structure, dict):
        conventional = record.get("conventional_cell")
        if isinstance(conventional, dict):
            return _extract_atoms_from_conventional_cell(conventional)
    if not isinstance(structure, dict):
        return None

    cell = _coerce_cell(
        structure.get("lattice_mat")
        or structure.get("cell")
        or structure.get("cell_vectors")
    )
    coords = structure.get("coords") or structure.get("positions") or structure.get("atomic_positions")
    species = structure.get("elements") or structure.get("species")

    if cell is None or not isinstance(coords, list) or not isinstance(species, list):
        return None
    if len(coords) != len(species) or len(coords) == 0:
        return None

    positions: List[List[float]] = []
    symbols: List[str] = []
    cartesian = bool(structure.get("cartesian", True))
    for idx, coord in enumerate(coords):
        parsed = _coerce_vector3(coord)
        symbol = _normalize_symbol(species[idx])
        if parsed is None or not symbol:
            return None
        positions.append(parsed)
        symbols.append(symbol)

    try:
        if cartesian:
            atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True)
        else:
            atoms = Atoms(symbols=symbols, scaled_positions=positions, cell=cell, pbc=True)
    except Exception:
        return None
    return atoms


def _build_summary_from_atoms(
    atoms: Atoms,
    *,
    formula: str,
    band_gap_ev: float,
    energy_value: float,
    xc_functional: str,
) -> Dict[str, Any]:
    fermi_energy_ev = 5.0
    occupied = [[1.0, 0.0]]
    eigenvalues = [[fermi_energy_ev - max(band_gap_ev, 0.0) - 0.4, fermi_energy_ev + max(band_gap_ev, 0.0) + 0.4]]
    if band_gap_ev <= 1.0e-6:
        eigenvalues = [[fermi_energy_ev - 0.05, fermi_energy_ev + 0.00001]]

    summary = build_summary(
        stdout_data={
            "calculation_type": "scf",
            "xc_functional": xc_functional,
            "ecutwfc_ry": 30.0,
            "ecutrho_ry": 240.0,
            "kgrid": [8, 8, 8],
            "smearing_type": "gaussian",
            "degauss_ry": 0.01,
            "converged": True,
            "scf_iterations": 8,
            "total_energy_ry": energy_value,
            "fermi_energy_ev": fermi_energy_ev,
        },
        xml_data={
            "alat_bohr": None,
            "cell_vectors": atoms.cell.array.tolist(),
            "atomic_positions": [
                {"label": str(atom.symbol), "position": [float(x) for x in atom.position]}
                for atom in atoms
            ],
            "converged": True,
            "scf_iterations": 8,
            "total_energy_ry": energy_value,
            "fermi_energy_ev": fermi_energy_ev,
            "eigenvalues_ev": eigenvalues,
            "occupations": occupied,
        },
    )
    summary["structure"]["source_formula"] = formula
    return summary


@contextmanager
def _temporary_env(name: str, value: Optional[str]) -> Any:
    previous = os.environ.get(name)
    try:
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def _safe_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _spacegroup_to_crystal_system(number: Optional[int]) -> Optional[str]:
    if number is None:
        return None
    if 1 <= number <= 2:
        return "triclinic"
    if 3 <= number <= 15:
        return "monoclinic"
    if 16 <= number <= 74:
        return "orthorhombic"
    if 75 <= number <= 142:
        return "tetragonal"
    if 143 <= number <= 167:
        return "trigonal"
    if 168 <= number <= 194:
        return "hexagonal"
    if 195 <= number <= 230:
        return "cubic"
    return None


def _patch_summary_descriptors_from_source(
    summary: Dict[str, Any],
    record: Dict[str, Any],
) -> Dict[str, Any]:
    structure = summary.get("structure") if isinstance(summary.get("structure"), dict) else {}
    descriptors = (
        structure.get("descriptors") if isinstance(structure.get("descriptors"), dict) else {}
    )
    if not isinstance(descriptors, dict):
        return summary

    source_spacegroup_number = _safe_int(
        record.get("spg_number")
        or record.get("spacegroup_number")
        or record.get("spg")
    )
    source_spacegroup_symbol = str(
        record.get("spg_symbol") or record.get("spacegroup") or ""
    ).strip()
    source_crystal_system = str(
        record.get("crystal_system") or record.get("crys") or ""
    ).strip().lower()
    if not source_crystal_system and source_spacegroup_number is not None:
        source_crystal_system = _spacegroup_to_crystal_system(source_spacegroup_number) or ""

    if source_spacegroup_number is not None:
        descriptors["spacegroup_number"] = source_spacegroup_number
    if source_spacegroup_symbol:
        descriptors["spacegroup_symbol"] = source_spacegroup_symbol
    if source_crystal_system:
        descriptors["crystal_system"] = source_crystal_system

    primitive_lengths = descriptors.get("primitive_cell_lengths_bohr")
    cell_lengths = descriptors.get("cell_lengths_bohr")
    if not isinstance(primitive_lengths, list) and isinstance(cell_lengths, list):
        descriptors["primitive_cell_lengths_bohr"] = list(cell_lengths[:3])

    primitive_angles = descriptors.get("primitive_cell_angles_deg")
    cell_angles = descriptors.get("cell_angles_deg")
    if not isinstance(primitive_angles, list) and isinstance(cell_angles, list):
        descriptors["primitive_cell_angles_deg"] = list(cell_angles[:3])

    primitive_volume = _safe_float(descriptors.get("primitive_volume_per_atom_bohr3"))
    volume_per_atom = _safe_float(descriptors.get("volume_per_atom_bohr3"))
    if primitive_volume is None and volume_per_atom is not None:
        descriptors["primitive_volume_per_atom_bohr3"] = float(volume_per_atom)

    if not isinstance(descriptors.get("fingerprint_v1"), list):
        primitive_lengths = descriptors.get("primitive_cell_lengths_bohr")
        primitive_angles = descriptors.get("primitive_cell_angles_deg")
        spacegroup_scaled = (
            float(source_spacegroup_number) / 230.0 if source_spacegroup_number is not None else 0.0
        )
        lengths = primitive_lengths if isinstance(primitive_lengths, list) else []
        angles = primitive_angles if isinstance(primitive_angles, list) else []
        descriptors["fingerprint_v1"] = [
            round(float(descriptors.get("primitive_volume_per_atom_bohr3") or 0.0), 6),
            round(float(min(lengths) if lengths else 0.0), 6),
            round(float(max(lengths) if lengths else 0.0), 6),
            round(float(sorted(angles)[len(angles) // 2] if angles else 0.0), 6),
            round(spacegroup_scaled, 6),
        ]

    structure["descriptors"] = descriptors
    summary["structure"] = structure
    return summary


def _normalize_source_record(
    record: Dict[str, Any],
    *,
    include_summary: bool = True,
    fast_source_descriptors: bool = False,
) -> Optional[Dict[str, Any]]:
    atoms = _extract_atoms_from_record(record)
    if atoms is None:
        return None

    explicit_formula = str(record.get("formula") or record.get("full_formula") or "").strip()
    derived_formula = _build_formula_from_symbols(list(atoms.get_chemical_symbols()))
    formula = explicit_formula or derived_formula
    if not formula:
        return None

    source_id = str(record.get("jid") or record.get("id") or "").strip() or formula
    band_gap_ev = _safe_float(
        record.get("mbj_bandgap")
        or record.get("optb88vdw_bandgap")
        or record.get("hse_gap")
        or record.get("bandgap")
        or record.get("mbj_gap")
        or record.get("op_gap")
    ) or 0.0
    formation_energy = _safe_float(
        record.get("formation_energy_peratom")
        or record.get("energy_per_atom")
        or record.get("form_enp")
    )
    if formation_energy is None:
        formation_energy = -10.0

    summary: Optional[Dict[str, Any]] = None
    descriptors: Dict[str, Any] = {}
    if include_summary:
        with _temporary_env(
            "QE_PARSER_SKIP_SPGLIB",
            "1" if bool(fast_source_descriptors) else None,
        ):
            summary = _build_summary_from_atoms(
                atoms,
                formula=formula,
                band_gap_ev=band_gap_ev,
                energy_value=formation_energy * max(len(atoms), 1),
                xc_functional="PBE",
            )
        if bool(fast_source_descriptors):
            summary = _patch_summary_descriptors_from_source(summary, record)
        descriptors = (
            (summary.get("structure") or {}).get("descriptors")
            if isinstance(summary.get("structure"), dict)
            else {}
        )
    polymorph = str(
        record.get("polymorph")
        or record.get("spg_symbol")
        or record.get("spacegroup")
        or record.get("crystal_system")
        or (descriptors.get("spacegroup_symbol") if isinstance(descriptors, dict) else "")
        or (descriptors.get("crystal_system") if isinstance(descriptors, dict) else "")
        or "unknown"
    ).strip()
    if not polymorph:
        polymorph = "unknown"

    dataset_name = str(record.get("source_dataset") or "").strip()
    if not dataset_name:
        if str(source_id).upper().startswith("JVASP-") or "jid" in record:
            dataset_name = "jarvis"
        elif "conventional_cell" in record:
            dataset_name = "cubic_crystals"
        else:
            dataset_name = "public_json"

    return {
        "source_id": source_id,
        "formula": formula,
        "polymorph": polymorph,
        "summary": summary,
        "band_gap_ev": band_gap_ev,
        "formation_energy": formation_energy,
        "source_dataset": dataset_name,
        "raw_record": record,
    }


def _group_records_by_formula_polymorph(
    records: Sequence[Dict[str, Any]],
    *,
    include_formulas: Optional[set[str]] = None,
) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    grouped: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for record in records:
        formula = str(record.get("formula") or "").strip()
        polymorph = str(record.get("polymorph") or "").strip()
        if not formula or not polymorph:
            continue
        if include_formulas is not None and formula not in include_formulas:
            continue
        polymorph_groups = grouped.setdefault(formula, {})
        polymorph_groups.setdefault(polymorph, []).append(record)
    return grouped


def _build_selection_stats(
    records: Sequence[Dict[str, Any]],
    *,
    include_formulas: Optional[set[str]] = None,
    min_group_size: int,
) -> Dict[str, Any]:
    grouped = _group_records_by_formula_polymorph(records, include_formulas=include_formulas)
    polymorph_group_count_by_formula: Dict[str, int] = {}
    eligible_polymorph_group_count_by_formula: Dict[str, int] = {}
    eligible_record_count_by_formula: Dict[str, int] = {}
    total_group_count = 0
    eligible_group_count = 0
    for formula, polymorph_groups in grouped.items():
        total_group_count += len(polymorph_groups)
        polymorph_group_count_by_formula[formula] = len(polymorph_groups)
        eligible_groups = [
            items for items in polymorph_groups.values() if len(items) >= max(1, int(min_group_size))
        ]
        eligible_group_count += len(eligible_groups)
        eligible_polymorph_group_count_by_formula[formula] = len(eligible_groups)
        eligible_record_count_by_formula[formula] = sum(len(items) for items in eligible_groups)

    family_count = len(grouped)
    formulas_with_2plus_poly = sum(
        1 for count in polymorph_group_count_by_formula.values() if count >= 2
    )
    formulas_with_2plus_eligible_poly = sum(
        1 for count in eligible_polymorph_group_count_by_formula.values() if count >= 2
    )
    top_formulas = sorted(
        (
            {
                "formula": formula,
                "polymorph_group_count": polymorph_group_count_by_formula.get(formula, 0),
                "eligible_polymorph_group_count": eligible_polymorph_group_count_by_formula.get(formula, 0),
                "eligible_record_count": eligible_record_count_by_formula.get(formula, 0),
            }
            for formula in grouped.keys()
        ),
        key=lambda item: (
            -int(item.get("eligible_polymorph_group_count") or 0),
            -int(item.get("eligible_record_count") or 0),
            str(item.get("formula") or ""),
        ),
    )[:20]

    return {
        "normalized_record_count": len(records),
        "formula_family_count": family_count,
        "polymorph_group_count": total_group_count,
        "eligible_polymorph_group_count": eligible_group_count,
        "min_group_size": int(min_group_size),
        "formulas_with_2plus_polymorph_groups": formulas_with_2plus_poly,
        "formulas_with_2plus_eligible_polymorph_groups": formulas_with_2plus_eligible_poly,
        "top_formulas": top_formulas,
    }


def _build_selected_preview(
    records: Sequence[Dict[str, Any]],
    *,
    include_formulas: Optional[set[str]],
    max_formulas: int,
    per_group: int,
    min_group_size: int,
    min_polymorph_groups_per_formula: int,
    max_polymorph_groups_per_formula: int,
    include_singleton_polymorph_distractors: bool,
    query_limit_per_group: int,
    query_group_min_size: int,
) -> Dict[str, Any]:
    selected = _select_records(
        records,
        max_formulas=max_formulas,
        per_group=per_group,
        min_group_size=min_group_size,
        min_polymorph_groups_per_formula=min_polymorph_groups_per_formula,
        max_polymorph_groups_per_formula=max_polymorph_groups_per_formula,
        include_singleton_polymorph_distractors=include_singleton_polymorph_distractors,
        include_formulas=include_formulas,
    )
    selected_grouped = _group_records_by_formula_polymorph(selected, include_formulas=None)
    family_count = len(selected_grouped)
    group_count = sum(len(polymorph_groups) for polymorph_groups in selected_grouped.values())
    query_count = 0
    for polymorph_groups in selected_grouped.values():
        for items in polymorph_groups.values():
            if len(items) >= max(1, int(query_group_min_size)):
                query_count += min(max(0, int(query_limit_per_group)), len(items))
    return {
        "selected_record_count": len(selected),
        "selected_formula_family_count": family_count,
        "selected_polymorph_group_count": group_count,
        "selected_query_case_count": query_count,
        "selection_parameters": {
            "max_formulas": int(max_formulas),
            "per_group": int(per_group),
            "min_group_size": int(min_group_size),
            "min_polymorph_groups_per_formula": int(min_polymorph_groups_per_formula),
            "max_polymorph_groups_per_formula": int(max_polymorph_groups_per_formula),
            "include_singleton_polymorph_distractors": bool(include_singleton_polymorph_distractors),
            "query_limit_per_group": int(query_limit_per_group),
            "query_group_min_size": int(query_group_min_size),
        },
    }


def _select_records(
    records: Sequence[Dict[str, Any]],
    *,
    max_formulas: int,
    per_group: int,
    min_group_size: int,
    min_polymorph_groups_per_formula: int,
    max_polymorph_groups_per_formula: int,
    include_singleton_polymorph_distractors: bool,
    include_formulas: Optional[set[str]] = None,
) -> List[Dict[str, Any]]:
    grouped = _group_records_by_formula_polymorph(records, include_formulas=include_formulas)

    eligible_formulas: List[Dict[str, Any]] = []
    for formula, polymorph_groups in grouped.items():
        eligible_groups = [
            {
                "polymorph": polymorph,
                "records": items,
            }
            for polymorph, items in polymorph_groups.items()
            if len(items) >= min_group_size
        ]
        if len(eligible_groups) < max(1, int(min_polymorph_groups_per_formula)):
            continue
        distractor_groups = []
        if include_singleton_polymorph_distractors:
            distractor_groups = [
                {
                    "polymorph": polymorph,
                    "records": items,
                }
                for polymorph, items in polymorph_groups.items()
                if len(items) < min_group_size
            ]
        eligible_formulas.append(
            {
                "formula": formula,
                "eligible_groups": sorted(
                    eligible_groups,
                    key=lambda item: (-len(item["records"]), str(item["polymorph"])),
                ),
                "distractor_groups": sorted(
                    distractor_groups,
                    key=lambda item: (-len(item["records"]), str(item["polymorph"])),
                ),
                "eligible_group_count": len(eligible_groups),
                "eligible_record_count": sum(len(item["records"]) for item in eligible_groups),
            }
        )

    selected: List[Dict[str, Any]] = []
    ordered_formulas = sorted(
        eligible_formulas,
        key=lambda item: (
            -int(item.get("eligible_group_count") or 0),
            -int(item.get("eligible_record_count") or 0),
            str(item.get("formula") or ""),
        ),
    )
    if max_formulas > 0:
        ordered_formulas = ordered_formulas[:max_formulas]

    for formula_entry in ordered_formulas:
        groups = list(formula_entry.get("eligible_groups") or [])
        if include_singleton_polymorph_distractors:
            groups.extend(list(formula_entry.get("distractor_groups") or []))
        if max_polymorph_groups_per_formula > 0:
            groups = groups[:max_polymorph_groups_per_formula]
        for group in groups:
            selected.extend((group.get("records") or [])[:per_group])
    return selected


def _build_cases(
    records: Sequence[Dict[str, Any]],
    *,
    query_limit_per_group: int,
    query_group_min_size: int,
    id_prefix: str = "",
) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        formula = str(record.get("formula") or "").strip()
        polymorph = str(record.get("polymorph") or "").strip()
        if not formula or not polymorph:
            continue
        key = f"{formula}::{polymorph}"
        grouped.setdefault(key, []).append(record)

    cases: List[Dict[str, Any]] = []
    for key, items in sorted(grouped.items(), key=lambda item: item[0]):
        formula, polymorph = key.split("::", 1)
        for index, record in enumerate(items):
            summary = record.get("summary")
            if not isinstance(summary, dict):
                continue
            raw_record = record.get("raw_record") if isinstance(record.get("raw_record"), dict) else {}
            entry_id = str(record.get("source_id") or f"{formula}-{polymorph}-{index}")
            case_id = f"{formula.lower()}_{polymorph.lower().replace(' ', '_')}_{index}"
            if id_prefix:
                case_id = f"{id_prefix}{case_id}"
            cases.append(
                {
                    "id": case_id,
                    "source": {
                        "dataset": str(record.get("source_dataset") or "public_json"),
                        "entry_id": entry_id,
                    },
                    "formula": formula,
                    "reduced_formula": str(raw_record.get("reduced_formula") or "").strip() or None,
                    "match_group": f"{formula.lower()}::{polymorph.lower().replace(' ', '_')}",
                    "query": len(items) >= max(1, int(query_group_min_size)) and index < query_limit_per_group,
                    "label_type": "positive",
                    "metadata": {
                        "family": formula,
                        "polymorph_label": polymorph,
                    },
                    "summary": summary,
                }
            )
    return cases


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build public_mini_polymorph_v1 benchmark JSON from a local public dataset JSON.",
    )
    parser.add_argument("--input-json", required=True, help="Local public dataset JSON path")
    parser.add_argument("--output", required=True, help="Output benchmark JSON path")
    parser.add_argument(
        "--max-groups",
        type=int,
        default=24,
        help="Maximum distinct formulas to keep. Use 0 for unlimited.",
    )
    parser.add_argument("--per-group", type=int, default=4, help="Maximum records per formula/polymorph group")
    parser.add_argument("--min-group-size", type=int, default=2, help="Minimum group size to keep")
    parser.add_argument(
        "--min-polymorph-groups-per-formula",
        type=int,
        default=1,
        help="Minimum number of retained polymorph groups required for a formula family.",
    )
    parser.add_argument(
        "--max-polymorph-groups-per-formula",
        type=int,
        default=0,
        help="Optional maximum retained polymorph groups per formula family. Use 0 for unlimited.",
    )
    parser.add_argument(
        "--include-singleton-polymorph-distractors",
        action="store_true",
        help="Retain singleton polymorph groups as corpus-only distractors after query-eligible groups.",
    )
    parser.add_argument("--query-limit-per-group", type=int, default=2, help="How many cases per group are query=true")
    parser.add_argument(
        "--query-group-min-size",
        type=int,
        default=2,
        help="Minimum selected group size required for query=true cases.",
    )
    parser.add_argument(
        "--include-formulas",
        help="Optional comma-separated formula allowlist applied before group selection.",
    )
    parser.add_argument(
        "--id-prefix",
        default="",
        help="Optional prefix added to every emitted case id.",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Print source and eligibility statistics without writing a benchmark file.",
    )
    parser.add_argument(
        "--fast-source-descriptors",
        action="store_true",
        help="Skip exact spglib canonicalization during build and backfill symmetry fields from source metadata.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        raw_records = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
        if not isinstance(raw_records, list):
            raise ValueError("input JSON must be a list.")
        include_formulas = _normalize_formula_filter(_parse_csv_tokens(args.include_formulas))
        normalized_records = []
        for record in raw_records:
            if not isinstance(record, dict):
                continue
            if include_formulas is not None:
                raw_formula = str(record.get("formula") or record.get("full_formula") or "").strip()
                if raw_formula and raw_formula not in include_formulas:
                    continue
            normalized = _normalize_source_record(
                record,
                include_summary=not bool(args.stats_only),
                fast_source_descriptors=bool(args.fast_source_descriptors),
            )
            if normalized is not None:
                normalized_records.append(normalized)
        stats = _build_selection_stats(
            normalized_records,
            include_formulas=include_formulas,
            min_group_size=max(1, int(args.min_group_size)),
        )
        if bool(args.stats_only):
            stats["selection_preview"] = _build_selected_preview(
                normalized_records,
                include_formulas=include_formulas,
                max_formulas=int(args.max_groups),
                per_group=max(1, int(args.per_group)),
                min_group_size=max(1, int(args.min_group_size)),
                min_polymorph_groups_per_formula=max(
                    1, int(args.min_polymorph_groups_per_formula)
                ),
                max_polymorph_groups_per_formula=max(
                    0, int(args.max_polymorph_groups_per_formula)
                ),
                include_singleton_polymorph_distractors=bool(
                    args.include_singleton_polymorph_distractors
                ),
                query_limit_per_group=max(0, int(args.query_limit_per_group)),
                query_group_min_size=max(1, int(args.query_group_min_size or args.min_group_size)),
            )
            print(json.dumps(stats, ensure_ascii=False, indent=2))
            return 0
        selected = _select_records(
            normalized_records,
            max_formulas=int(args.max_groups),
            per_group=max(1, int(args.per_group)),
            min_group_size=max(1, int(args.min_group_size)),
            min_polymorph_groups_per_formula=max(1, int(args.min_polymorph_groups_per_formula)),
            max_polymorph_groups_per_formula=max(0, int(args.max_polymorph_groups_per_formula)),
            include_singleton_polymorph_distractors=bool(args.include_singleton_polymorph_distractors),
            include_formulas=include_formulas,
        )
        cases = _build_cases(
            selected,
            query_limit_per_group=max(0, int(args.query_limit_per_group)),
            query_group_min_size=max(1, int(args.query_group_min_size or args.min_group_size)),
            id_prefix=str(args.id_prefix or ""),
        )
        if not cases:
            raise ValueError("No benchmark cases were generated. Check the input structures and fields.")
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"Failed to build public mini polymorph dataset: {exc}", file=sys.stderr)
        return 1

    print(f"wrote {len(cases)} cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
