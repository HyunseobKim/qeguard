import os
import re
import tempfile
import xml.etree.ElementTree as ET
from math import gcd
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols

try:
    import spglib
except Exception:
    spglib = None

PARSER_VERSION = "1.1.0"

RY_TO_EV = 13.605693009
HA_TO_EV = 27.211386018
ANGSTROM_TO_BOHR = 1.889726125
_METAL_GAP_THRESHOLD_EV = 1.0e-4

_FLOAT_PATTERN = re.compile(
    r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[Ee][-+]?\d+)?"
)


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _parse_float_tokens(text: str) -> List[float]:
    if not text:
        return []
    return [float(token) for token in _FLOAT_PATTERN.findall(text)]


def _local_name(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.rsplit("}", 1)[-1]
    return tag


def _normalize_energy_unit(unit: Optional[str]) -> Optional[str]:
    if not unit:
        return None
    normalized = str(unit).strip().lower()
    if not normalized:
        return None
    if "ry" in normalized or "ryd" in normalized:
        return "ry"
    if "ha" in normalized or "hartree" in normalized or normalized in {"a.u.", "au"}:
        return "ha"
    if "ev" in normalized or "electron" in normalized:
        return "ev"
    return None


def _normalize_length_unit(unit: Optional[str]) -> Optional[str]:
    if not unit:
        return None
    normalized = str(unit).strip().lower()
    if "bohr" in normalized or normalized == "a.u.":
        return "bohr"
    if "ang" in normalized:
        return "angstrom"
    if "alat" in normalized:
        return "alat"
    return None


def _extract_unit_from_element(element: Optional[ET.Element]) -> Optional[str]:
    if element is None:
        return None
    for key in ("units", "unit", "UNITS", "Unit", "Units"):
        if key in element.attrib:
            return str(element.attrib[key])
    return None


def _convert_energy(
    value: Optional[float], from_unit: Optional[str], to_unit: str
) -> Optional[float]:
    if value is None:
        return None
    source = _normalize_energy_unit(from_unit)
    target = _normalize_energy_unit(to_unit)
    if target is None:
        return value
    if source is None:
        return value
    if source == target:
        return value
    if source == "ha":
        value_ev = value * HA_TO_EV
    elif source == "ry":
        value_ev = value * RY_TO_EV
    else:
        value_ev = value
    if target == "ev":
        return value_ev
    if target == "ha":
        return value_ev / HA_TO_EV
    if target == "ry":
        return value_ev / RY_TO_EV
    return value


def _last_match_float(text: str, pattern: str, *, flags: int = re.IGNORECASE) -> Optional[float]:
    matches = re.findall(pattern, text, flags=flags)
    if not matches:
        return None
    return _safe_float(matches[-1])


def _last_match_text(text: str, pattern: str, *, flags: int = re.IGNORECASE) -> Optional[str]:
    matches = re.findall(pattern, text, flags=flags)
    if not matches:
        return None
    last = matches[-1]
    if isinstance(last, tuple):
        if not last:
            return None
        last = last[0]
    return str(last).strip() or None


def _find_first_element(root: ET.Element, names: Sequence[str]) -> Optional[ET.Element]:
    target = {name.lower() for name in names}
    for element in root.iter():
        if _local_name(element.tag).lower() in target:
            return element
    return None


def _iter_elements_by_name(root: ET.Element, names: Sequence[str]) -> Iterable[ET.Element]:
    target = {name.lower() for name in names}
    for element in root.iter():
        if _local_name(element.tag).lower() in target:
            yield element


def _find_descendant_by_name(element: ET.Element, names: Sequence[str]) -> Optional[ET.Element]:
    target = {name.lower() for name in names}
    for child in element.iter():
        if child is element:
            continue
        if _local_name(child.tag).lower() in target:
            return child
    return None


def _parse_bool_text(value: Any) -> Optional[bool]:
    text = str(value or "").strip().lower()
    if not text:
        return None
    if text in {"true", "t", "yes", "y", "1"}:
        return True
    if text in {"false", "f", "no", "n", "0"}:
        return False
    return None


def _extract_alat_bohr(root: ET.Element) -> Optional[float]:
    for element in root.iter():
        for key in ("alat", "ALAT"):
            if key in element.attrib:
                return _safe_float(element.attrib[key])
    element = _find_first_element(root, ["alat", "lattice_parameter", "LATTICE_PARAMETER"])
    if element is None:
        return None
    alat = _safe_float((element.text or "").strip())
    if alat is None:
        return None
    length_unit = _normalize_length_unit(_extract_unit_from_element(element))
    if length_unit == "angstrom":
        return alat * ANGSTROM_TO_BOHR
    return alat


def _extract_cell_vectors(root: ET.Element) -> List[List[float]]:
    vectors: List[List[float]] = []
    for name in ("a1", "a2", "a3"):
        element = _find_first_element(root, [name])
        if element is None:
            continue
        values = _parse_float_tokens(element.text or "")
        if len(values) >= 3:
            vectors.append(values[:3])
    return vectors


def _extract_atomic_positions(root: ET.Element) -> List[Dict[str, Any]]:
    atoms: List[Dict[str, Any]] = []
    seen: set = set()
    for element in root.iter():
        tag_name = _local_name(element.tag).lower()
        if tag_name != "atom" and not tag_name.startswith("atom."):
            continue
        coords = _parse_float_tokens(element.text or "")
        if len(coords) < 3:
            for key in ("tau", "position", "xyz"):
                coords = _parse_float_tokens(element.attrib.get(key, ""))
                if len(coords) >= 3:
                    break
        if len(coords) < 3:
            continue
        label = (
            element.attrib.get("name")
            or element.attrib.get("specie")
            or element.attrib.get("species")
            or element.attrib.get("SPECIES")
            or "X"
        )
        rounded_pos = tuple(round(value, 12) for value in coords[:3])
        dedupe_key = (str(label), rounded_pos)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        atoms.append(
            {
                "label": str(label),
                "position": coords[:3],
            }
        )
    return atoms


def _build_species_counts(atoms: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for atom in atoms:
        if not isinstance(atom, dict):
            continue
        label = str(atom.get("label") or "").strip()
        if not label:
            continue
        counts[label] = int(counts.get(label, 0)) + 1
    return dict(sorted(counts.items(), key=lambda item: item[0]))


def _build_reduced_formula(species_counts: Dict[str, int]) -> str:
    positive_counts = [int(count) for count in species_counts.values() if int(count) > 0]
    if not positive_counts:
        return ""
    common_divisor = positive_counts[0]
    for count in positive_counts[1:]:
        common_divisor = gcd(common_divisor, count)
    if common_divisor <= 0:
        common_divisor = 1
    parts: List[str] = []
    for element, count in species_counts.items():
        reduced_count = int(count) // common_divisor
        if reduced_count <= 0:
            continue
        if reduced_count == 1:
            parts.append(element)
        else:
            parts.append(f"{element}{reduced_count}")
    return "".join(parts)


def _build_full_formula(species_counts: Dict[str, int]) -> str:
    parts: List[str] = []
    for element, count in sorted(species_counts.items()):
        if count <= 0:
            continue
        if count == 1:
            parts.append(element)
        else:
            parts.append(f"{element}{count}")
    return "".join(parts)


def _normalize_species_symbol(label: Any) -> Optional[str]:
    text = str(label or "").strip()
    if not text:
        return None
    match = re.match(r"([A-Z][a-z]?)", text)
    if not match:
        return None
    symbol = match.group(1)
    if symbol not in atomic_numbers:
        return None
    return symbol


def _cell_lengths_and_angles(cell_array: np.ndarray) -> Tuple[List[float], List[float]]:
    lengths = np.linalg.norm(cell_array, axis=1)
    angles: List[float] = []
    vector_pairs = ((0, 1), (1, 2), (0, 2))
    for left, right in vector_pairs:
        denom = lengths[left] * lengths[right]
        if denom <= 0:
            return [float(value) for value in lengths.tolist()], []
        cosine = float(np.dot(cell_array[left], cell_array[right]) / denom)
        cosine = max(-1.0, min(1.0, cosine))
        angles.append(float(np.degrees(np.arccos(cosine))))
    return [float(value) for value in lengths.tolist()], angles


def _build_ase_atoms(
    cell_vectors: Sequence[Sequence[Any]],
    atomic_positions: Sequence[Dict[str, Any]],
) -> Optional[Atoms]:
    cell_array = _to_2d_float_array(cell_vectors)
    if cell_array is None or cell_array.shape != (3, 3):
        return None
    symbols: List[str] = []
    positions: List[List[float]] = []
    for atom in atomic_positions:
        if not isinstance(atom, dict):
            continue
        symbol = _normalize_species_symbol(atom.get("label"))
        raw_position = atom.get("position")
        if symbol is None or not isinstance(raw_position, list) or len(raw_position) < 3:
            continue
        coords = [_safe_float(raw_position[0]), _safe_float(raw_position[1]), _safe_float(raw_position[2])]
        if any(value is None for value in coords):
            continue
        symbols.append(symbol)
        positions.append([float(coords[0]), float(coords[1]), float(coords[2])])
    if not symbols or len(symbols) != len(positions):
        return None
    try:
        return Atoms(symbols=symbols, positions=positions, cell=cell_array, pbc=True)
    except Exception:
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


def _compute_pbc_local_descriptors(atoms: Atoms) -> Dict[str, Any]:
    descriptors: Dict[str, Any] = {
        "nn_distance_min_bohr": None,
        "nn_distance_median_bohr": None,
        "nn_distance_max_bohr": None,
        "bond_distance_median_bohr": None,
        "bond_distance_max_bohr": None,
        "coordination_proxy_median": None,
        "coordination_proxy_max": None,
        "coordination_by_species": {},
    }
    atom_count = len(atoms)
    if atom_count < 2:
        return descriptors

    distance_matrix = atoms.get_all_distances(mic=True)
    nearest_distances: List[float] = []
    shell_distances: List[float] = []
    coordination_counts: List[int] = []
    coordination_by_species: Dict[str, List[int]] = {}

    for atom_index in range(atom_count):
        row = np.asarray(distance_matrix[atom_index], dtype=float)
        positive = row[row > 1.0e-8]
        if positive.size == 0:
            continue
        nearest = float(np.min(positive))
        nearest_distances.append(nearest)
        threshold = nearest * 1.25
        shell = positive[positive <= threshold]
        if shell.size == 0:
            continue
        coordination = int(shell.size)
        coordination_counts.append(coordination)
        shell_distances.extend(float(value) for value in shell.tolist())
        symbol = str(atoms[atom_index].symbol)
        coordination_by_species.setdefault(symbol, []).append(coordination)

    if nearest_distances:
        descriptors["nn_distance_min_bohr"] = float(min(nearest_distances))
        descriptors["nn_distance_median_bohr"] = float(np.median(nearest_distances))
        descriptors["nn_distance_max_bohr"] = float(max(nearest_distances))
    if shell_distances:
        descriptors["bond_distance_median_bohr"] = float(np.median(shell_distances))
        descriptors["bond_distance_max_bohr"] = float(max(shell_distances))
    if coordination_counts:
        descriptors["coordination_proxy_median"] = float(np.median(coordination_counts))
        descriptors["coordination_proxy_max"] = int(max(coordination_counts))
    if coordination_by_species:
        descriptors["coordination_by_species"] = {
            species: float(np.median(values))
            for species, values in sorted(coordination_by_species.items(), key=lambda item: item[0])
            if values
        }
    return descriptors


def _compute_symmetry_and_canonical_descriptors(atoms: Atoms) -> Dict[str, Any]:
    descriptors: Dict[str, Any] = {
        "spacegroup_number": None,
        "spacegroup_symbol": None,
        "crystal_system": None,
        "primitive_atom_count": None,
        "primitive_cell_lengths_bohr": None,
        "primitive_cell_angles_deg": None,
        "primitive_cell_volume_bohr3": None,
        "primitive_volume_per_atom_bohr3": None,
        "canonical_species_counts": {},
        "fingerprint_v1": None,
    }
    if spglib is None or _spglib_disabled():
        return descriptors

    try:
        cell = (
            np.asarray(atoms.cell.array, dtype=float),
            np.asarray(atoms.get_scaled_positions(wrap=True), dtype=float),
            np.asarray(atoms.numbers, dtype=int),
        )
        dataset = spglib.get_symmetry_dataset(cell, symprec=1.0e-3, angle_tolerance=5.0)
        if dataset is not None:
            number_value = getattr(dataset, "number", None)
            if number_value is None:
                try:
                    number_value = dataset["number"]
                except Exception:
                    number_value = None
            symbol_value = getattr(dataset, "international", None)
            if symbol_value is None:
                try:
                    symbol_value = dataset["international"]
                except Exception:
                    symbol_value = None
            number = int(number_value) if number_value is not None else None
            descriptors["spacegroup_number"] = number
            descriptors["spacegroup_symbol"] = (
                str(symbol_value).strip() or None if symbol_value is not None else None
            )
            descriptors["crystal_system"] = _spacegroup_to_crystal_system(number)

        primitive = spglib.standardize_cell(
            cell,
            to_primitive=True,
            no_idealize=False,
            symprec=1.0e-3,
            angle_tolerance=5.0,
        )
        if primitive is None:
            return descriptors
        primitive_lattice, primitive_scaled_positions, primitive_numbers = primitive
        primitive_lattice_array = np.asarray(primitive_lattice, dtype=float)
        primitive_lengths, primitive_angles = _cell_lengths_and_angles(primitive_lattice_array)
        primitive_volume = float(abs(np.linalg.det(primitive_lattice_array)))
        primitive_atom_count = int(len(primitive_numbers))
        primitive_species_counts: Dict[str, int] = {}
        for number in primitive_numbers:
            symbol = str(chemical_symbols[int(number)])
            primitive_species_counts[symbol] = int(primitive_species_counts.get(symbol, 0)) + 1

        descriptors["primitive_atom_count"] = primitive_atom_count
        descriptors["primitive_cell_lengths_bohr"] = primitive_lengths
        descriptors["primitive_cell_angles_deg"] = primitive_angles
        descriptors["primitive_cell_volume_bohr3"] = primitive_volume
        if primitive_atom_count > 0:
            descriptors["primitive_volume_per_atom_bohr3"] = primitive_volume / primitive_atom_count
        descriptors["canonical_species_counts"] = dict(
            sorted(primitive_species_counts.items(), key=lambda item: item[0])
        )

        spacegroup_scaled = (
            float(descriptors["spacegroup_number"]) / 230.0
            if descriptors["spacegroup_number"] is not None
            else 0.0
        )
        fingerprint = [
            round(float(descriptors["primitive_volume_per_atom_bohr3"] or 0.0), 6),
            round(float(min(primitive_lengths) if primitive_lengths else 0.0), 6),
            round(float(max(primitive_lengths) if primitive_lengths else 0.0), 6),
            round(float(np.median(primitive_angles) if primitive_angles else 0.0), 6),
            round(spacegroup_scaled, 6),
        ]
        descriptors["fingerprint_v1"] = fingerprint
        _ = primitive_scaled_positions
        return descriptors
    except Exception:
        return descriptors


def _compute_structure_descriptors(
    cell_vectors: Sequence[Sequence[Any]],
    atomic_positions: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    descriptors: Dict[str, Any] = {
        "species_counts": {},
        "reduced_formula": "",
        "species_count": 0,
        "atom_count": 0,
        "cell_lengths_bohr": None,
        "cell_angles_deg": None,
        "cell_volume_bohr3": None,
        "volume_per_atom_bohr3": None,
        "lattice_anisotropy": None,
        "nn_distance_min_bohr": None,
        "nn_distance_median_bohr": None,
        "nn_distance_max_bohr": None,
        "bond_distance_median_bohr": None,
        "bond_distance_max_bohr": None,
        "coordination_proxy_median": None,
        "coordination_proxy_max": None,
        "coordination_by_species": {},
        "spacegroup_number": None,
        "spacegroup_symbol": None,
        "crystal_system": None,
        "primitive_atom_count": None,
        "primitive_cell_lengths_bohr": None,
        "primitive_cell_angles_deg": None,
        "primitive_cell_volume_bohr3": None,
        "primitive_volume_per_atom_bohr3": None,
        "canonical_species_counts": {},
        "fingerprint_v1": None,
    }

    species_counts = _build_species_counts(atomic_positions)
    atom_count = int(sum(species_counts.values()))
    descriptors["species_counts"] = species_counts
    descriptors["reduced_formula"] = _build_reduced_formula(species_counts)
    descriptors["species_count"] = len(species_counts)
    descriptors["atom_count"] = atom_count

    cell_array = _to_2d_float_array(cell_vectors)
    if cell_array is not None and cell_array.shape == (3, 3):
        lengths = np.linalg.norm(cell_array, axis=1)
        min_length = float(np.min(lengths))
        max_length = float(np.max(lengths))
        descriptors["cell_lengths_bohr"] = [float(value) for value in lengths.tolist()]
        descriptors["cell_volume_bohr3"] = float(abs(np.linalg.det(cell_array)))
        if atom_count > 0 and descriptors["cell_volume_bohr3"] is not None:
            descriptors["volume_per_atom_bohr3"] = (
                float(descriptors["cell_volume_bohr3"]) / float(atom_count)
            )
        if min_length > 0:
            descriptors["lattice_anisotropy"] = max_length / min_length

        _, angles = _cell_lengths_and_angles(cell_array)
        if len(angles) == 3:
            descriptors["cell_angles_deg"] = angles

    positions: List[List[float]] = []
    normalized_symbols: List[str] = []
    for atom in atomic_positions:
        if not isinstance(atom, dict):
            continue
        raw_position = atom.get("position")
        if not isinstance(raw_position, list) or len(raw_position) < 3:
            continue
        coords = [_safe_float(raw_position[0]), _safe_float(raw_position[1]), _safe_float(raw_position[2])]
        if any(value is None for value in coords):
            continue
        positions.append([float(coords[0]), float(coords[1]), float(coords[2])])
        normalized_symbols.append(_normalize_species_symbol(atom.get("label")) or "X")

    atoms = _build_ase_atoms(cell_vectors, atomic_positions)
    if atoms is not None:
        descriptors.update(_compute_pbc_local_descriptors(atoms))
        descriptors.update(_compute_symmetry_and_canonical_descriptors(atoms))
        return descriptors

    if len(positions) >= 2:
        position_array = np.asarray(positions, dtype=float)
        distance_matrix = np.linalg.norm(
            position_array[:, np.newaxis, :] - position_array[np.newaxis, :, :],
            axis=2,
        )
        positive_distances = distance_matrix[distance_matrix > 1.0e-12]
        if positive_distances.size > 0:
            nn_min = float(np.min(positive_distances))
            descriptors["nn_distance_min_bohr"] = nn_min
            descriptors["nn_distance_median_bohr"] = float(np.median(positive_distances))
            descriptors["nn_distance_max_bohr"] = float(np.max(positive_distances))
            descriptors["bond_distance_median_bohr"] = float(np.median(positive_distances))
            descriptors["bond_distance_max_bohr"] = float(np.max(positive_distances))

            threshold = nn_min * 1.25
            coordination_counts: List[int] = []
            coordination_by_species: Dict[str, List[int]] = {}
            for atom_index, row in enumerate(distance_matrix):
                neighbor_count = int(np.sum((row > 1.0e-12) & (row <= threshold)))
                coordination_counts.append(neighbor_count)
                symbol = normalized_symbols[atom_index] if atom_index < len(normalized_symbols) else None
                if symbol and symbol != "X":
                    coordination_by_species.setdefault(symbol, []).append(neighbor_count)
            if coordination_counts:
                descriptors["coordination_proxy_median"] = float(np.median(coordination_counts))
                descriptors["coordination_proxy_max"] = int(max(coordination_counts))
            if coordination_by_species:
                descriptors["coordination_by_species"] = {
                    species: float(np.median(values))
                    for species, values in sorted(coordination_by_species.items(), key=lambda item: item[0])
                    if values
                }

    return descriptors


def build_structure_payload(
    cell_vectors: Sequence[Sequence[Any]],
    atomic_positions: Sequence[Dict[str, Any]],
    *,
    alat_bohr: Optional[float] = None,
) -> Dict[str, Any]:
    descriptors = _compute_structure_descriptors(cell_vectors, atomic_positions)
    species_counts = (
        descriptors.get("species_counts")
        if isinstance(descriptors.get("species_counts"), dict)
        else {}
    )
    return {
        "formula": _build_full_formula(species_counts),
        "alat_bohr": _coerce_float(alat_bohr),
        "cell_vectors": [
            [_coerce_float(vector[idx]) for idx in range(min(len(vector), 3))]
            for vector in (cell_vectors or [])
            if isinstance(vector, (list, tuple)) and len(vector) >= 3
        ],
        "atomic_positions": [
            {
                "label": str(atom.get("label") or "X"),
                "position": [
                    _coerce_float(atom["position"][idx])
                    for idx in range(min(len(atom["position"]), 3))
                ],
            }
            for atom in (atomic_positions or [])
            if isinstance(atom, dict)
            and isinstance(atom.get("position"), (list, tuple))
            and len(atom.get("position") or []) >= 3
        ],
        "descriptors": descriptors,
    }


def build_structure_payload_from_atoms(atoms: Atoms) -> Dict[str, Any]:
    if not isinstance(atoms, Atoms):
        raise ValueError("atoms must be an ASE Atoms instance.")
    cell_vectors = (atoms.cell.array * ANGSTROM_TO_BOHR).tolist()
    atomic_positions = []
    for symbol, position in zip(atoms.get_chemical_symbols(), atoms.get_positions()):
        atomic_positions.append(
            {
                "label": str(symbol or "X"),
                "position": [float(value) * ANGSTROM_TO_BOHR for value in position[:3]],
            }
        )
    alat_bohr = None
    try:
        lengths = atoms.cell.lengths()
        if len(lengths) >= 1:
            alat_bohr = float(max(lengths)) * ANGSTROM_TO_BOHR
    except Exception:
        alat_bohr = None
    return build_structure_payload(
        cell_vectors=cell_vectors,
        atomic_positions=atomic_positions,
        alat_bohr=alat_bohr,
    )


def _preprocess_cif_text(content: str) -> str:
    lines = str(content or "").splitlines()
    modified = False
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith("cif file written using jarvis-tools"):
            lines[idx] = f"# {stripped}"
            modified = True
    if not str(content or "").lstrip().lower().startswith("data_"):
        lines.insert(0, "data_image")
        modified = True
    if not modified:
        return str(content or "")
    return "\n".join(lines) + "\n"


def build_structure_payload_from_file(file_path: Any) -> Dict[str, Any]:
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"structure file does not exist: {path}")
    try:
        import ase.io as ase_io
    except Exception as exc:
        raise RuntimeError("ASE is not installed, so the structure file cannot be read.") from exc

    suffix = path.suffix.lower()
    temp_path: Optional[Path] = None
    try:
        read_path = path
        if suffix == ".cif":
            raw_content = path.read_text(encoding="utf-8")
            adjusted = _preprocess_cif_text(raw_content)
            if adjusted != raw_content:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    suffix=".cif",
                    encoding="utf-8",
                    delete=False,
                ) as handle:
                    handle.write(adjusted)
                    temp_path = Path(handle.name)
                read_path = temp_path
        atoms = ase_io.read(str(read_path))
        return build_structure_payload_from_atoms(atoms)
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass


def _extract_monkhorst_pack_grid(root: ET.Element) -> Optional[List[int]]:
    for element in _iter_elements_by_name(root, ["monkhorst_pack", "MONKHORST_PACK"]):
        nk1 = element.attrib.get("nk1")
        nk2 = element.attrib.get("nk2")
        nk3 = element.attrib.get("nk3")
        if nk1 is None or nk2 is None or nk3 is None:
            continue
        try:
            return [int(nk1), int(nk2), int(nk3)]
        except (TypeError, ValueError):
            continue
    return None


def _extract_scalar_energy(
    root: ET.Element, candidate_names: Sequence[str], *, default_unit: str
) -> Tuple[Optional[float], str]:
    for element in _iter_elements_by_name(root, candidate_names):
        values = _parse_float_tokens(element.text or "")
        if not values:
            continue
        raw_value = values[0]
        unit = _normalize_energy_unit(_extract_unit_from_element(element)) or default_unit
        return raw_value, unit
    return None, default_unit


def _convert_nested_energies(
    values: List[List[float]], from_unit: Optional[str], to_unit: str
) -> List[List[float]]:
    converted: List[List[float]] = []
    for row in values:
        converted.append(
            [
                _convert_energy(value, from_unit, to_unit) if value is not None else value
                for value in row
            ]
        )
    return converted


def parse_qe_stdout(stdout_text: str) -> Dict[str, Any]:
    text = stdout_text or ""

    calculation_type = _last_match_text(
        text, r"\bcalculation\s*=\s*['\"]?([A-Za-z_]+)['\"]?"
    )
    if calculation_type is None:
        calculation_type = _last_match_text(
            text,
            r"^\s*calculation\s+([A-Za-z_][A-Za-z0-9_]*)\b(?:\s*\||\s*$)",
            flags=re.IGNORECASE | re.MULTILINE,
        )
    total_energy_ry = _last_match_float(
        text, r"!\s*total energy\s*=\s*([-\d.Ee+]+)\s*Ry"
    )
    if total_energy_ry is None:
        total_energy_ry = _last_match_float(
            text, r"\btotal energy\s*=\s*([-\d.Ee+]+)\s*Ry"
        )

    converged = None
    if re.search(r"convergence has been achieved", text, flags=re.IGNORECASE):
        converged = True
    elif re.search(r"convergence\s+not\s+achieved", text, flags=re.IGNORECASE):
        converged = False

    iterations = None
    iterations_match = re.search(
        r"convergence has been achieved in\s+(\d+)\s+iterations",
        text,
        flags=re.IGNORECASE,
    )
    if iterations_match:
        iterations = int(iterations_match.group(1))
    else:
        iteration_lines = re.findall(r"\biteration\s*#\s*\d+", text, flags=re.IGNORECASE)
        if iteration_lines:
            iterations = len(iteration_lines)

    ecutwfc_ry = _last_match_float(
        text,
        r"kinetic-energy cutoff\s*=\s*([-\d.Ee+]+)\s*Ry",
    )
    if ecutwfc_ry is None:
        ecutwfc_ry = _last_match_float(text, r"\becutwfc\s*=\s*([-\d.Ee+]+)")
    if ecutwfc_ry is None:
        ecutwfc_ry = _last_match_float(
            text,
            r"^\s*ecutwfc\s+([-\d.Ee+]+)\b(?:\s*\||\s*$)",
            flags=re.IGNORECASE | re.MULTILINE,
        )

    ecutrho_ry = _last_match_float(
        text,
        r"charge density cutoff\s*=\s*([-\d.Ee+]+)\s*Ry",
    )
    if ecutrho_ry is None:
        ecutrho_ry = _last_match_float(text, r"\becutrho\s*=\s*([-\d.Ee+]+)")
    if ecutrho_ry is None:
        ecutrho_ry = _last_match_float(
            text,
            r"^\s*ecutrho\s+([-\d.Ee+]+)\b(?:\s*\||\s*$)",
            flags=re.IGNORECASE | re.MULTILINE,
        )

    nk1 = _last_match_text(text, r"\bnk1\s*=\s*(\d+)")
    nk2 = _last_match_text(text, r"\bnk2\s*=\s*(\d+)")
    nk3 = _last_match_text(text, r"\bnk3\s*=\s*(\d+)")
    kgrid: Optional[List[int]] = None
    if nk1 and nk2 and nk3:
        kgrid = [int(nk1), int(nk2), int(nk3)]
    else:
        kpoints_block = re.search(
            r"K_POINTS\s+\w+\s*\n\s*(\d+)\s+(\d+)\s+(\d+)\s+\d+\s+\d+\s+\d+",
            text,
            flags=re.IGNORECASE,
        )
        if kpoints_block:
            kgrid = [int(kpoints_block.group(1)), int(kpoints_block.group(2)), int(kpoints_block.group(3))]
    if kgrid is None:
        nk1_tbl = _last_match_text(
            text, r"\|\s*K_POINTS_automatic\s+nk1\s+(\d+)", flags=re.IGNORECASE
        )
        nk2_tbl = _last_match_text(
            text, r"\|\s*K_POINTS_automatic\s+nk2\s+(\d+)", flags=re.IGNORECASE
        )
        nk3_tbl = _last_match_text(
            text, r"\|\s*K_POINTS_automatic\s+nk3\s+(\d+)", flags=re.IGNORECASE
        )
        if nk1_tbl and nk2_tbl and nk3_tbl:
            kgrid = [int(nk1_tbl), int(nk2_tbl), int(nk3_tbl)]

    smearing_type = _last_match_text(text, r"\bsmearing\s*=\s*['\"]?([A-Za-z_\-]+)['\"]?")
    if smearing_type is None:
        smearing_type = _last_match_text(
            text,
            r"^\s*smearing\s+([A-Za-z_\-]+)\b(?:\s*\||\s*$)",
            flags=re.IGNORECASE | re.MULTILINE,
        )
    if smearing_type is None:
        smearing_type = _last_match_text(
            text,
            r"number of k points\s*=\s*\d+\s+([A-Za-z_\-]+)\s+smearing",
            flags=re.IGNORECASE,
        )

    degauss_ry = _last_match_float(text, r"\bdegauss\s*=\s*([-\d.Ee+]+)")
    if degauss_ry is None:
        degauss_ry = _last_match_float(
            text,
            r"^\s*degauss\s+([-\d.Ee+]+)\b(?:\s*\||\s*$)",
            flags=re.IGNORECASE | re.MULTILINE,
        )
    if degauss_ry is None:
        degauss_ry = _last_match_float(
            text,
            r"smearing,\s*width\s*\(Ry\)\s*=\s*([-\d.Ee+]+)",
            flags=re.IGNORECASE,
        )

    xc_functional = _last_match_text(text, r"Exchange-correlation\s*=\s*([^\n]+)")
    fermi_energy_ev = _last_match_float(text, r"the Fermi energy is\s*([-\d.Ee+]+)\s*ev")

    return {
        "calculation_type": calculation_type,
        "total_energy_ry": total_energy_ry,
        "scf_iterations": iterations,
        "converged": converged,
        "ecutwfc_ry": ecutwfc_ry,
        "ecutrho_ry": ecutrho_ry,
        "kgrid": kgrid,
        "smearing_type": smearing_type,
        "degauss_ry": degauss_ry,
        "xc_functional": xc_functional,
        "fermi_energy_ev": fermi_energy_ev,
    }


def parse_qe_xml(xml_path: str) -> Dict[str, Any]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    preferred_root = _find_first_element(root, ["output", "OUTPUT"]) or root
    xml_default_energy_unit = (
        _normalize_energy_unit(_extract_unit_from_element(root)) or "ry"
    )

    roots_to_try: List[ET.Element] = [preferred_root]
    if preferred_root is not root:
        roots_to_try.append(root)

    alat_bohr = _extract_alat_bohr(preferred_root)
    if alat_bohr is None and preferred_root is not root:
        alat_bohr = _extract_alat_bohr(root)

    cell_vectors = _extract_cell_vectors(preferred_root)
    if not cell_vectors and preferred_root is not root:
        cell_vectors = _extract_cell_vectors(root)

    atomic_positions = _extract_atomic_positions(preferred_root)
    if not atomic_positions and preferred_root is not root:
        atomic_positions = _extract_atomic_positions(root)

    total_energy_raw: Optional[float] = None
    total_energy_unit: str = xml_default_energy_unit
    for source_root in roots_to_try:
        total_energy_raw, total_energy_unit = _extract_scalar_energy(
            source_root,
            ["etot", "total_energy", "TOTAL_ENERGY"],
            default_unit=xml_default_energy_unit,
        )
        if total_energy_raw is not None:
            break
    total_energy_ry = _convert_energy(total_energy_raw, total_energy_unit, "ry")

    fermi_raw: Optional[float] = None
    fermi_unit: str = xml_default_energy_unit
    for source_root in roots_to_try:
        fermi_raw, fermi_unit = _extract_scalar_energy(
            source_root,
            ["fermi_energy", "FERMI_ENERGY", "efermi", "fermi"],
            default_unit=xml_default_energy_unit,
        )
        if fermi_raw is not None:
            break
    fermi_energy_ev = _convert_energy(fermi_raw, fermi_unit, "ev")

    ecutwfc_raw: Optional[float] = None
    ecutwfc_unit: str = xml_default_energy_unit
    ecutrho_raw: Optional[float] = None
    ecutrho_unit: str = xml_default_energy_unit
    for source_root in roots_to_try:
        if ecutwfc_raw is None:
            ecutwfc_raw, ecutwfc_unit = _extract_scalar_energy(
                source_root,
                ["ecutwfc", "ECUTWFC"],
                default_unit=xml_default_energy_unit,
            )
        if ecutrho_raw is None:
            ecutrho_raw, ecutrho_unit = _extract_scalar_energy(
                source_root,
                ["ecutrho", "ECUTRHO"],
                default_unit=xml_default_energy_unit,
            )
        if ecutwfc_raw is not None and ecutrho_raw is not None:
            break
    ecutwfc_ry = _convert_energy(ecutwfc_raw, ecutwfc_unit, "ry")
    ecutrho_ry = _convert_energy(ecutrho_raw, ecutrho_unit, "ry")

    calculation_type = None
    calculation_element = _find_first_element(root, ["calculation", "CALCULATION"])
    if calculation_element is not None and calculation_element.text:
        calculation_type = calculation_element.text.strip() or None

    xc_functional = None
    for source_root in roots_to_try:
        xc_element = _find_first_element(
            source_root,
            ["functional", "FUNCTIONAL", "xc_functional", "XC_FUNCTIONAL"],
        )
        if xc_element is not None and xc_element.text:
            xc_functional = xc_element.text.strip() or None
        if xc_functional:
            break

    kgrid = _extract_monkhorst_pack_grid(preferred_root)
    if kgrid is None and preferred_root is not root:
        kgrid = _extract_monkhorst_pack_grid(root)

    smearing_type = None
    degauss_ry = None
    for source_root in roots_to_try:
        smearing_element = _find_first_element(source_root, ["smearing", "SMEARING"])
        if smearing_element is None:
            continue
        if smearing_type is None and smearing_element.text:
            smearing_type = smearing_element.text.strip() or None
        degauss_value = (
            smearing_element.attrib.get("degauss")
            or smearing_element.attrib.get("DEGAUSS")
            or smearing_element.attrib.get("Degauss")
        )
        degauss_raw = _safe_float(degauss_value)
        if degauss_raw is not None:
            degauss_unit = (
                _normalize_energy_unit(_extract_unit_from_element(smearing_element))
                or xml_default_energy_unit
            )
            degauss_ry = _convert_energy(degauss_raw, degauss_unit, "ry")
        if smearing_type is not None or degauss_ry is not None:
            break

    converged = None
    scf_iterations = None
    for source_root in roots_to_try:
        convergence_element = _find_first_element(
            source_root,
            ["convergence_achieved", "CONVERGENCE_ACHIEVED"],
        )
        if convergence_element is not None:
            converged = _parse_bool_text(convergence_element.text)
        if scf_iterations is None:
            nsteps_element = _find_first_element(
                source_root,
                ["n_scf_steps", "N_SCF_STEPS"],
            )
            if nsteps_element is not None:
                parsed = _safe_float(nsteps_element.text)
                if parsed is not None:
                    scf_iterations = int(parsed)
        if converged is not None or scf_iterations is not None:
            break

    eigenvalues: List[List[float]] = []
    occupations: List[List[float]] = []
    eigen_unit: Optional[str] = None

    for source_root in roots_to_try:
        for ks_block in _iter_elements_by_name(source_root, ["ks_energies", "KS_ENERGIES"]):
            eig_element = _find_descendant_by_name(ks_block, ["eigenvalues", "EIGENVALUES"])
            if eig_element is None:
                continue
            eig_values = _parse_float_tokens(eig_element.text or "")
            if not eig_values:
                continue
            occ_element = _find_descendant_by_name(ks_block, ["occupations", "OCCUPATIONS"])
            occ_values = _parse_float_tokens(occ_element.text or "") if occ_element is not None else []
            eigenvalues.append(eig_values)
            occupations.append(occ_values)
            if eigen_unit is None:
                eigen_unit = (
                    _normalize_energy_unit(_extract_unit_from_element(eig_element))
                    or xml_default_energy_unit
                )
        if eigenvalues:
            break

    if not eigenvalues:
        for source_root in roots_to_try:
            for eig_element in _iter_elements_by_name(source_root, ["eigenvalues", "EIGENVALUES"]):
                eig_values = _parse_float_tokens(eig_element.text or "")
                if not eig_values:
                    continue
                eigenvalues.append(eig_values)
                if eigen_unit is None:
                    eigen_unit = (
                        _normalize_energy_unit(_extract_unit_from_element(eig_element))
                        or xml_default_energy_unit
                    )
            if eigenvalues:
                break

    if not occupations:
        for source_root in roots_to_try:
            for occ_element in _iter_elements_by_name(source_root, ["occupations", "OCCUPATIONS"]):
                occ_values = _parse_float_tokens(occ_element.text or "")
                if occ_values:
                    occupations.append(occ_values)
            if occupations:
                break

    # QE XML often omits per-tag units and relies on document-level Hartree units.
    # We therefore use root/unit defaults when eigenvalue tags do not provide units.
    eigenvalues_ev = _convert_nested_energies(eigenvalues, eigen_unit or xml_default_energy_unit, "ev")

    return {
        "calculation_type": calculation_type,
        "xc_functional": xc_functional,
        "ecutwfc_ry": ecutwfc_ry,
        "ecutrho_ry": ecutrho_ry,
        "kgrid": kgrid,
        "smearing_type": smearing_type,
        "degauss_ry": degauss_ry,
        "converged": converged,
        "scf_iterations": scf_iterations,
        "alat_bohr": alat_bohr,
        "cell_vectors": cell_vectors,
        "atomic_positions": atomic_positions,
        "total_energy_ry": total_energy_ry,
        "fermi_energy_ev": fermi_energy_ev,
        "eigenvalues_ev": eigenvalues_ev,
        "occupations": occupations if occupations else None,
    }


def _to_2d_float_array(values: Any) -> Optional[np.ndarray]:
    if values is None:
        return None
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.size == 0:
        return None
    if array.ndim == 1:
        array = array[np.newaxis, :]
    if array.ndim > 2:
        first_dim = int(array.shape[0])
        array = array.reshape(first_dim, -1)
    return array


def compute_band_gap(
    eigenvalues: Any, occupations: Any, fermi_energy: Optional[float]
) -> Dict[str, Any]:
    result = {
        "band_gap_eV": None,
        "is_metal": None,
        "gap_type": None,
        "VBM": None,
        "CBM": None,
    }
    eig = _to_2d_float_array(eigenvalues)
    if eig is None:
        return result

    occ = _to_2d_float_array(occupations)
    if occ is not None:
        nk = min(int(eig.shape[0]), int(occ.shape[0]))
        nb = min(int(eig.shape[1]), int(occ.shape[1]))
        eig = eig[:nk, :nb]
        occ = occ[:nk, :nb]
        occupied_mask = occ > 0.5
    else:
        if fermi_energy is None:
            return result
        # QE occupation array may be absent in some XML outputs. In that case
        # we classify states relative to the Fermi level.
        occupied_mask = eig <= float(fermi_energy)

    unoccupied_mask = ~occupied_mask
    if not np.any(occupied_mask) or not np.any(unoccupied_mask):
        result.update({"band_gap_eV": 0.0, "is_metal": True, "gap_type": "metal"})
        return result

    occ_vals = np.where(occupied_mask, eig, -np.inf)
    unocc_vals = np.where(unoccupied_mask, eig, np.inf)

    vbm = float(np.max(occ_vals))
    cbm = float(np.min(unocc_vals))
    gap = cbm - vbm

    if not np.isfinite(gap):
        return result

    vbm_k = int(np.argwhere((eig == vbm) & occupied_mask)[0][0])
    cbm_k = int(np.argwhere((eig == cbm) & unoccupied_mask)[0][0])

    is_metal = gap < _METAL_GAP_THRESHOLD_EV
    if is_metal:
        gap_type = "metal"
        gap = 0.0
    else:
        gap_type = "direct" if vbm_k == cbm_k else "indirect"

    result.update(
        {
            "band_gap_eV": float(gap),
            "is_metal": bool(is_metal),
            "gap_type": gap_type,
            "VBM": vbm,
            "CBM": cbm,
        }
    )
    return result


def _coerce_float(value: Any) -> Optional[float]:
    return _safe_float(value)


def _coerce_int_list3(value: Any) -> Optional[List[int]]:
    if not isinstance(value, list) or len(value) != 3:
        return None
    converted: List[int] = []
    for item in value:
        try:
            converted.append(int(item))
        except (TypeError, ValueError):
            return None
    return converted


def build_summary(stdout_data: Dict[str, Any], xml_data: Dict[str, Any]) -> Dict[str, Any]:
    stdout_data = stdout_data or {}
    xml_data = xml_data or {}

    calculation_type = stdout_data.get("calculation_type")
    if calculation_type is None:
        calculation_type = xml_data.get("calculation_type")

    xc_functional = stdout_data.get("xc_functional")
    if xc_functional is None:
        xc_functional = xml_data.get("xc_functional")

    ecutwfc_ry = stdout_data.get("ecutwfc_ry")
    if ecutwfc_ry is None:
        ecutwfc_ry = xml_data.get("ecutwfc_ry")

    ecutrho_ry = stdout_data.get("ecutrho_ry")
    if ecutrho_ry is None:
        ecutrho_ry = xml_data.get("ecutrho_ry")

    kgrid = stdout_data.get("kgrid")
    if kgrid is None:
        kgrid = xml_data.get("kgrid")

    smearing_type = stdout_data.get("smearing_type")
    if smearing_type is None:
        smearing_type = xml_data.get("smearing_type")

    degauss_ry = stdout_data.get("degauss_ry")
    if degauss_ry is None:
        degauss_ry = xml_data.get("degauss_ry")

    total_energy_ry = stdout_data.get("total_energy_ry")
    if total_energy_ry is None:
        total_energy_ry = xml_data.get("total_energy_ry")

    fermi_energy_ev = stdout_data.get("fermi_energy_ev")
    if fermi_energy_ev is None:
        fermi_energy_ev = xml_data.get("fermi_energy_ev")

    converged = stdout_data.get("converged")
    if converged is None:
        converged = xml_data.get("converged")

    scf_iterations = stdout_data.get("scf_iterations")
    if scf_iterations is None:
        scf_iterations = xml_data.get("scf_iterations")

    band_gap = compute_band_gap(
        xml_data.get("eigenvalues_ev"),
        xml_data.get("occupations"),
        _coerce_float(fermi_energy_ev),
    )
    cell_vectors = xml_data.get("cell_vectors") or []
    atomic_positions = xml_data.get("atomic_positions") or []
    structure_descriptors = _compute_structure_descriptors(cell_vectors, atomic_positions)

    return {
        "calculation": {
            "type": calculation_type,
            "xc_functional": xc_functional,
            "ecutwfc_Ry": _coerce_float(ecutwfc_ry),
            "ecutrho_Ry": _coerce_float(ecutrho_ry),
            "kgrid": _coerce_int_list3(kgrid),
            "smearing": smearing_type,
            "degauss_Ry": _coerce_float(degauss_ry),
        },
        "structure": {
            "alat_bohr": _coerce_float(xml_data.get("alat_bohr")),
            "cell_vectors": cell_vectors,
            "atomic_positions": atomic_positions,
            "descriptors": structure_descriptors,
        },
        "scf_result": {
            "converged": converged,
            "iterations": scf_iterations,
            "total_energy_Ry": _coerce_float(total_energy_ry),
            "fermi_energy_eV": _coerce_float(fermi_energy_ev),
        },
        "electronic_structure": {
            "band_gap_eV": _coerce_float(band_gap.get("band_gap_eV")),
            "is_metal": band_gap.get("is_metal"),
            "gap_type": band_gap.get("gap_type"),
        },
    }


__all__ = [
    "PARSER_VERSION",
    "parse_qe_stdout",
    "parse_qe_xml",
    "compute_band_gap",
    "build_summary",
    "build_structure_payload",
    "build_structure_payload_from_atoms",
    "build_structure_payload_from_file",
]
def _spglib_disabled() -> bool:
    return str(os.environ.get("QE_PARSER_SKIP_SPGLIB") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

