from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


RY_TO_EV = 13.605693122994
BOHR_TO_ANGSTROM = 0.529177210903
ROOT = Path(os.environ.get("QE_CASE_STUDY_ROOT", Path(__file__).resolve().parents[1]))
PSEUDO_DIR = ROOT / "pseudos"
WORK_DIR = ROOT / "work"
RESULTS_DIR = ROOT / "results"


@dataclass(frozen=True)
class Structure:
    material: str
    label: str
    elements: tuple[str, ...]
    cell: tuple[tuple[float, float, float], ...]
    positions: tuple[tuple[str, float, float, float], ...]
    positions_mode: str = "crystal"
    assume_isolated: str | None = None


@dataclass(frozen=True)
class Task:
    task_id: str
    structure: Structure
    ecut_scale: float
    kgrid: tuple[int, int, int]
    occupations: str
    smearing: str | None = None
    degauss_Ry: float | None = None
    tags: tuple[str, ...] = ()
    scientific_objective: str = "total_energy"


def _cell_metrics(
    cell: tuple[tuple[float, float, float], ...],
    kgrid: tuple[int, int, int],
    *,
    two_dimensional: bool,
) -> dict[str, Any]:
    a, b, c = cell

    def cross(left: tuple[float, float, float], right: tuple[float, float, float]) -> tuple[float, float, float]:
        return (
            left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0],
        )

    def dot(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
        return sum(x * y for x, y in zip(left, right))

    volume = abs(dot(a, cross(b, c)))
    reciprocal = tuple(
        tuple(2.0 * math.pi * component / volume for component in vector)
        for vector in (cross(b, c), cross(c, a), cross(a, b))
    )
    spacings = [
        math.sqrt(dot(vector, vector)) / max(1, grid)
        for vector, grid in zip(reciprocal, kgrid)
    ]
    periodic_axes = (0, 1) if two_dimensional else (0, 1, 2)
    return {
        "cell_volume_A3": volume,
        "reciprocal_spacings_Ainv": spacings,
        "max_periodic_reciprocal_spacing_Ainv": max(spacings[index] for index in periodic_axes),
        "periodic_dimensions": len(periodic_axes),
    }


def _structures() -> dict[str, Structure]:
    si_a = 5.431
    al_a = 4.0495
    mgo_a = 4.212
    mos2_a = 3.18
    mos2_c = 20.0
    h = math.sqrt(3.0) * mos2_a / 2.0
    zfrac = 1.56 / mos2_c
    tio2_a = 3.784
    tio2_c = 9.515
    tio2_u = 0.208
    si_primitive_cell = (
        (0.0, si_a / 2.0, si_a / 2.0),
        (si_a / 2.0, 0.0, si_a / 2.0),
        (si_a / 2.0, si_a / 2.0, 0.0),
    )
    fcc_positions = (
        ("Si", 0.0, 0.0, 0.0),
        ("Si", 0.0, 0.5, 0.5),
        ("Si", 0.5, 0.0, 0.5),
        ("Si", 0.5, 0.5, 0.0),
        ("Si", 0.25, 0.25, 0.25),
        ("Si", 0.25, 0.75, 0.75),
        ("Si", 0.75, 0.25, 0.75),
        ("Si", 0.75, 0.75, 0.25),
    )
    mos2_cell = ((mos2_a, 0.0, 0.0), (-mos2_a / 2.0, h, 0.0), (0.0, 0.0, mos2_c))
    mos2_positions = (
        ("Mo", 0.0, 0.0, 0.5),
        ("S", 1.0 / 3.0, 2.0 / 3.0, 0.5 + zfrac),
        ("S", 1.0 / 3.0, 2.0 / 3.0, 0.5 - zfrac),
    )
    supercell = (
        (2.0 * mos2_a, 0.0, 0.0),
        (-mos2_a, 2.0 * h, 0.0),
        (0.0, 0.0, mos2_c),
    )
    super_positions: list[tuple[str, float, float, float]] = []
    for tx in (0, 1):
        for ty in (0, 1):
            for element, x, y, z in mos2_positions:
                super_positions.append((element, (x + tx) / 2.0, (y + ty) / 2.0, z))
    tio2_primitive_cell = (
        (-tio2_a / 2.0, tio2_a / 2.0, tio2_c / 2.0),
        (tio2_a / 2.0, -tio2_a / 2.0, tio2_c / 2.0),
        (tio2_a / 2.0, tio2_a / 2.0, -tio2_c / 2.0),
    )
    tio2_primitive_positions = (
        ("Ti", 0.0, 0.0, 0.0),
        ("Ti", 0.75, 0.25, 0.5),
        ("O", tio2_u, tio2_u, 0.0),
        ("O", 0.958, 0.458, 0.5),
        ("O", 0.542, 0.042, 0.5),
        ("O", 1.0 - tio2_u, 1.0 - tio2_u, 0.0),
    )
    tio2_conventional_positions = (
        ("Ti", 0.0, 0.0, 0.0),
        ("Ti", 0.5, 0.5, 0.5),
        ("Ti", 0.0, 0.5, 0.25),
        ("Ti", 0.5, 0.0, 0.75),
        ("O", 0.0, 0.0, tio2_u),
        ("O", 0.5, 0.5, 0.5 + tio2_u),
        ("O", 0.0, 0.5, 0.25 + tio2_u),
        ("O", 0.5, 0.0, 0.75 + tio2_u),
        ("O", 0.5, 0.0, 0.75 - tio2_u),
        ("O", 0.0, 0.5, 0.25 - tio2_u),
        ("O", 0.5, 0.5, 0.5 - tio2_u),
        ("O", 0.0, 0.0, 1.0 - tio2_u),
    )
    return {
        "si_primitive": Structure(
            "si",
            "primitive Si cell in the diamond structure",
            ("Si",),
            si_primitive_cell,
            (("Si", 0.0, 0.0, 0.0), ("Si", 0.25, 0.25, 0.25)),
        ),
        "si_primitive_strained": Structure(
            "si",
            "isotropically expanded primitive Si cell in the diamond structure (+1%)",
            ("Si",),
            tuple(tuple(1.01 * value for value in vector) for vector in si_primitive_cell),
            (("Si", 0.0, 0.0, 0.0), ("Si", 0.25, 0.25, 0.25)),
        ),
        "si_conventional": Structure(
            "si",
            "conventional Si cell in the diamond structure",
            ("Si",),
            ((si_a, 0.0, 0.0), (0.0, si_a, 0.0), (0.0, 0.0, si_a)),
            fcc_positions,
        ),
        "al_primitive": Structure(
            "al",
            "primitive face-centered-cubic Al cell",
            ("Al",),
            ((0.0, al_a / 2.0, al_a / 2.0), (al_a / 2.0, 0.0, al_a / 2.0), (al_a / 2.0, al_a / 2.0, 0.0)),
            (("Al", 0.0, 0.0, 0.0),),
        ),
        "al_primitive_strained": Structure(
            "al",
            "isotropically expanded primitive face-centered-cubic Al cell (+1%)",
            ("Al",),
            tuple(
                tuple(1.01 * value for value in vector)
                for vector in ((0.0, al_a / 2.0, al_a / 2.0), (al_a / 2.0, 0.0, al_a / 2.0), (al_a / 2.0, al_a / 2.0, 0.0))
            ),
            (("Al", 0.0, 0.0, 0.0),),
        ),
        "mgo_displaced": Structure(
            "mgo",
            "rocksalt MgO with displaced O",
            ("Mg", "O"),
            ((0.0, mgo_a / 2.0, mgo_a / 2.0), (mgo_a / 2.0, 0.0, mgo_a / 2.0), (mgo_a / 2.0, mgo_a / 2.0, 0.0)),
            (("Mg", 0.0, 0.0, 0.0), ("O", mgo_a / 2.0 + 0.03, mgo_a / 2.0, mgo_a / 2.0)),
            positions_mode="angstrom",
        ),
        "mos2_primitive": Structure(
            "mos2", "monolayer 2H-MoS2 primitive", ("Mo", "S"), mos2_cell, mos2_positions, assume_isolated="2D"
        ),
        "mos2_supercell_2x2": Structure(
            "mos2",
            "monolayer 2H-MoS2 2x2 supercell",
            ("Mo", "S"),
            supercell,
            tuple(super_positions),
            assume_isolated="2D",
        ),
        "tio2_anatase_primitive": Structure(
            "tio2",
            "anatase TiO2 primitive",
            ("Ti", "O"),
            tio2_primitive_cell,
            tio2_primitive_positions,
        ),
        "tio2_anatase_conventional": Structure(
            "tio2",
            "anatase TiO2 conventional",
            ("Ti", "O"),
            ((tio2_a, 0.0, 0.0), (0.0, tio2_a, 0.0), (0.0, 0.0, tio2_c)),
            tio2_conventional_positions,
        ),
        "tio2_anatase_displaced": Structure(
            "tio2",
            "anatase TiO2 primitive with O displaced by 0.02 angstrom",
            ("Ti", "O"),
            tio2_primitive_cell,
            (
                ("Ti", 0.0, 0.0, 0.0),
                ("Ti", 0.0, 1.892, 2.37875),
                ("O", 0.02, 0.0, 1.97912),
                ("O", 0.0, 1.892, 4.35787),
                ("O", 0.0, 1.892, 0.39963),
                ("O", 0.0, 0.0, 7.53588),
            ),
            positions_mode="angstrom",
        ),
    }


def _tasks(suite: str) -> list[Task]:
    structures = _structures()
    smoke = [
        Task("si_primitive_smoke", structures["si_primitive"], 1.0, (4, 4, 4), "fixed", tags=("smoke",)),
        Task("al_primitive_smoke", structures["al_primitive"], 1.0, (6, 6, 6), "smearing", "mv", 0.02, ("smoke",)),
        Task("mgo_displaced_smoke", structures["mgo_displaced"], 1.0, (4, 4, 4), "fixed", tags=("smoke",), scientific_objective="forces"),
        Task("mos2_primitive_smoke", structures["mos2_primitive"], 1.0, (4, 4, 1), "fixed", tags=("smoke",)),
    ]
    if suite == "smoke":
        return smoke

    if suite == "tio2":
        tasks: list[Task] = []
        for scale in (0.5, 0.67, 0.8, 1.0, 1.2):
            tasks.append(
                Task(
                    f"tio2_primitive_ecut_{scale:.2f}",
                    structures["tio2_anatase_primitive"],
                    scale,
                    (10, 10, 10),
                    "fixed",
                    tags=("tio2_extension", "cutoff", "energy"),
                )
            )
        for grid in (4, 6, 8, 12):
            tasks.append(
                Task(
                    f"tio2_primitive_k{grid}",
                    structures["tio2_anatase_primitive"],
                    1.2,
                    (grid, grid, grid),
                    "fixed",
                    tags=("tio2_extension", "kgrid", "energy"),
                )
            )
        for label, grid in (
            ("copied", (10, 10, 10)),
            ("derived", (9, 9, 3)),
            ("reference", (14, 14, 6)),
        ):
            tasks.append(
                Task(
                    f"tio2_conventional_{label}",
                    structures["tio2_anatase_conventional"],
                    1.2,
                    grid,
                    "fixed",
                    tags=("tio2_extension", "representation", label),
                )
            )
        for scale in (0.5, 0.8, 1.0, 1.2):
            tasks.append(
                Task(
                    f"tio2_force_ecut_{scale:.2f}",
                    structures["tio2_anatase_displaced"],
                    scale,
                    (10, 10, 10),
                    "fixed",
                    tags=("tio2_extension", "force", "cutoff"),
                    scientific_objective="forces",
                )
            )
        return tasks

    tasks: list[Task] = []
    for scale in (0.6, 0.8, 1.0, 1.2, 1.4):
        tasks.append(Task(f"si_primitive_ecut_{scale:.1f}", structures["si_primitive"], scale, (12, 12, 12), "fixed", tags=("cutoff", "reference")))
    for grid in (4, 6, 8, 10, 12, 14):
        tasks.append(Task(f"si_primitive_k{grid}", structures["si_primitive"], 1.2, (grid, grid, grid), "fixed", tags=("kgrid",)))
    tasks.append(Task("si_primitive_k7_representation_trap", structures["si_primitive"], 1.2, (7, 7, 7), "fixed", tags=("representation_trap",)))
    for grid in (3, 4, 5, 6, 7):
        tasks.append(Task(f"si_conventional_k{grid}", structures["si_conventional"], 1.2, (grid, grid, grid), "fixed", tags=("representation",)))
    tasks.append(Task("si_strained_safe", structures["si_primitive_strained"], 1.0, (12, 12, 12), "fixed", tags=("safe_reuse",)))

    for grid in (6, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40):
        tasks.append(Task(f"al_scf_k{grid}", structures["al_primitive"], 1.2, (grid, grid, grid), "smearing", "mv", 0.02, ("kgrid", "metal")))
    for degauss in (0.005, 0.01, 0.02, 0.04):
        suffix = str(degauss).replace(".", "p")
        tasks.append(Task(f"al_scf_degauss_{suffix}", structures["al_primitive"], 1.2, (16, 16, 16), "smearing", "mv", degauss, ("workflow", "metal")))
    tasks.append(Task("al_dos_tetrahedra", structures["al_primitive"], 1.2, (24, 24, 24), "tetrahedra", tags=("workflow_trap",), scientific_objective="dos"))
    tasks.append(Task("al_strained_safe", structures["al_primitive_strained"], 1.0, (16, 16, 16), "smearing", "mv", 0.02, ("safe_reuse",)))

    for scale in (0.25, 0.35, 0.5, 0.65, 0.8, 1.0, 1.2, 1.4):
        tasks.append(Task(f"mgo_force_ecut_{scale:.2f}", structures["mgo_displaced"], scale, (8, 8, 8), "fixed", tags=("cutoff", "force"), scientific_objective="forces"))
    for grid in (2, 4, 6, 8, 10):
        tasks.append(Task(f"mgo_force_k{grid}", structures["mgo_displaced"], 1.2, (grid, grid, grid), "fixed", tags=("kgrid", "force"), scientific_objective="forces"))

    for scale in (0.7, 0.85, 1.0, 1.2):
        tasks.append(Task(f"mos2_primitive_ecut_{scale:.2f}", structures["mos2_primitive"], scale, (12, 12, 1), "fixed", tags=("cutoff", "2d")))
    for grid in (4, 6, 8, 10, 12, 15):
        tasks.append(Task(f"mos2_primitive_k{grid}", structures["mos2_primitive"], 1.2, (grid, grid, 1), "fixed", tags=("kgrid", "2d")))
    for grid in (2, 3, 4, 5, 6):
        tasks.append(Task(f"mos2_supercell_k{grid}", structures["mos2_supercell_2x2"], 1.2, (grid, grid, 1), "fixed", tags=("representation", "2d")))
    return tasks


def _load_pseudos() -> dict[str, Any]:
    path = PSEUDO_DIR / "selected_manifest.json"
    if not path.exists():
        raise RuntimeError("Missing pseudos/selected_manifest.json; run scripts/fetch_sssp.py first")
    return json.loads(path.read_text(encoding="utf-8"))


def _input_text(task: Task, pseudos: dict[str, Any], outdir: Path) -> tuple[str, dict[str, Any]]:
    pseudo_entries = pseudos["elements"]
    element_specs = [pseudo_entries[element] for element in task.structure.elements]
    ecutwfc = max(float(item["cutoff_wfc_Ry"]) for item in element_specs) * task.ecut_scale
    ecutrho = max(float(item["cutoff_rho_Ry"]) for item in element_specs) * task.ecut_scale
    nat = len(task.structure.positions)
    lines = [
        "&CONTROL",
        "  calculation = 'scf'",
        f"  prefix = '{task.task_id}'",
        f"  outdir = '{outdir.as_posix()}'",
        f"  pseudo_dir = '{PSEUDO_DIR.as_posix()}'",
        "  tprnfor = .true.",
        "  tstress = .true.",
        "  disk_io = 'none'",
        "/",
        "&SYSTEM",
        "  ibrav = 0",
        f"  nat = {nat}",
        f"  ntyp = {len(task.structure.elements)}",
        "  input_dft = 'PBE'",
        f"  ecutwfc = {ecutwfc:.8f}",
        f"  ecutrho = {ecutrho:.8f}",
        f"  occupations = '{task.occupations}'",
    ]
    if task.smearing:
        lines.append(f"  smearing = '{task.smearing}'")
    if task.degauss_Ry is not None:
        lines.append(f"  degauss = {task.degauss_Ry:.8f}")
    if task.structure.assume_isolated:
        lines.append(f"  assume_isolated = '{task.structure.assume_isolated}'")
    lines.extend(
        [
            "/",
            "&ELECTRONS",
            "  conv_thr = 1.0d-10",
            "  electron_maxstep = 120",
            "  mixing_beta = 0.4",
            "/",
            "ATOMIC_SPECIES",
        ]
    )
    masses = {"Al": 26.9815385, "Mg": 24.305, "Mo": 95.95, "O": 15.999, "S": 32.06, "Si": 28.085, "Ti": 47.867}
    for element in task.structure.elements:
        lines.append(f"  {element} {masses[element]:.8f} {pseudo_entries[element]['filename']}")
    lines.append("CELL_PARAMETERS angstrom")
    for vector in task.structure.cell:
        lines.append("  " + " ".join(f"{value:.12f}" for value in vector))
    lines.append(f"ATOMIC_POSITIONS {task.structure.positions_mode}")
    for element, x, y, z in task.structure.positions:
        lines.append(f"  {element} {x:.12f} {y:.12f} {z:.12f}")
    lines.extend(
        [
            "K_POINTS automatic",
            f"  {task.kgrid[0]} {task.kgrid[1]} {task.kgrid[2]} 0 0 0",
            "",
        ]
    )
    metadata = {
        "task_id": task.task_id,
        "material": task.structure.material,
        "structure_label": task.structure.label,
        "nat": nat,
        "ecut_scale": task.ecut_scale,
        "ecutwfc_Ry": ecutwfc,
        "ecutrho_Ry": ecutrho,
        "kgrid": list(task.kgrid),
        "occupations": task.occupations,
        "smearing": task.smearing,
        "degauss_Ry": task.degauss_Ry,
        "tags": list(task.tags),
        "scientific_objective": task.scientific_objective,
        "method_signature": {
            "code": "Quantum ESPRESSO pw.x",
            "input_dft": "PBE",
            "spin_mode": "nonmagnetic",
            "spin_orbit": False,
            "assume_isolated": task.structure.assume_isolated,
            "pseudopotentials": {
                element: {
                    "filename": pseudo_entries[element]["filename"],
                    "sha256": pseudo_entries[element]["sha256"],
                }
                for element in task.structure.elements
            },
        },
    }
    metadata.update(
        _cell_metrics(
            task.structure.cell,
            task.kgrid,
            two_dimensional=task.structure.assume_isolated == "2D",
        )
    )
    return "\n".join(lines), metadata


def _last_float(pattern: str, text: str) -> float | None:
    matches = re.findall(pattern, text, flags=re.MULTILINE | re.IGNORECASE)
    return float(matches[-1]) if matches else None


def _duration_seconds(value: str) -> float:
    value = value.replace(" ", "")
    match = re.fullmatch(
        r"(?:(?P<hours>[0-9.]+)h)?(?:(?P<minutes>[0-9.]+)m)?(?P<seconds>[0-9.]+)s",
        value.strip(),
    )
    if not match:
        raise ValueError(f"Unsupported QE duration: {value}")
    return (
        3600.0 * float(match.group("hours") or 0.0)
        + 60.0 * float(match.group("minutes") or 0.0)
        + float(match.group("seconds"))
    )


def _parse_output(text: str, metadata: dict[str, Any], wall_seconds: float, returncode: int) -> dict[str, Any]:
    energy_ry = _last_float(r"!\s+total energy\s+=\s+([-+0-9.Ee]+)\s+Ry", text)
    force_matches = re.findall(
        r"atom\s+\d+\s+type\s+\d+\s+force\s+=\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)",
        text,
        flags=re.IGNORECASE,
    )
    force_vectors_ry_bohr = [[float(value) for value in match] for match in force_matches]
    force_conversion = RY_TO_EV / BOHR_TO_ANGSTROM
    force_vectors_ev_a = [
        [component * force_conversion for component in vector]
        for vector in force_vectors_ry_bohr
    ]
    max_force_ev_a = (
        max(abs(component) for vector in force_vectors_ry_bohr for component in vector) * force_conversion
        if force_vectors_ry_bohr
        else None
    )
    iteration_counts = [int(value) for value in re.findall(r"convergence has been achieved in\s+(\d+)\s+iterations", text)]
    kpoints = _last_float(r"number of k points=\s*([0-9]+)", text)
    plane_waves = _last_float(r"number of plane waves\s*=\s*([0-9]+)", text)
    pw_gvectors = _last_float(r"^\s*Sum\s+\d+\s+\d+\s+\d+\s+\d+\s+\d+\s+(\d+)\s*$", text)
    timing_matches = re.findall(
        r"PWSCF\s*:\s*(.*?)\s+CPU\s+(.*?)\s+WALL",
        text,
        flags=re.IGNORECASE,
    )
    qe_cpu_seconds = _duration_seconds(timing_matches[-1][0]) if timing_matches else None
    qe_wall_seconds = _duration_seconds(timing_matches[-1][1]) if timing_matches else None
    energy_ev_atom = energy_ry * RY_TO_EV / metadata["nat"] if energy_ry is not None else None
    return {
        **metadata,
        "success": returncode == 0 and "JOB DONE." in text and energy_ry is not None,
        "returncode": returncode,
        "wall_seconds_external": round(wall_seconds, 6),
        "total_energy_Ry": energy_ry,
        "total_energy_eV_per_atom": energy_ev_atom,
        "max_force_component_eV_per_A": max_force_ev_a,
        "force_vectors_eV_per_A": force_vectors_ev_a or None,
        "scf_iterations": sum(iteration_counts) if iteration_counts else None,
        "irreducible_kpoints": int(kpoints) if kpoints is not None else None,
        "plane_waves": int(plane_waves) if plane_waves is not None else None,
        "pw_gvectors": int(pw_gvectors) if pw_gvectors is not None else None,
        "qe_cpu_seconds": qe_cpu_seconds,
        "qe_wall_seconds": qe_wall_seconds,
        "qe_job_done": "JOB DONE." in text,
        "convergence_not_achieved": "convergence NOT achieved" in text,
    }


def _run_task(task: Task, pseudos: dict[str, Any], *, force: bool) -> dict[str, Any]:
    task_dir = WORK_DIR / task.task_id
    input_path = task_dir / f"{task.task_id}.in"
    output_path = task_dir / f"{task.task_id}.out"
    metadata_path = task_dir / f"{task.task_id}.metadata.json"
    scratch_dir = Path("/tmp/qeguard_qe") / task.task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    input_text, metadata = _input_text(task, pseudos, scratch_dir)
    mpi_procs = max(1, int(os.environ.get("QE_MPI_PROCS", "1")))
    command = ["pw.x"]
    if mpi_procs > 1:
        command = ["mpirun", "--allow-run-as-root", "-np", str(mpi_procs), "pw.x"]
    metadata["execution_signature"] = {
        "mpi_processes": mpi_procs,
        "omp_threads": int(os.environ.get("OMP_NUM_THREADS", "1")),
        "command": command,
    }
    hash_payload = input_text + "\n" + json.dumps(metadata["execution_signature"], sort_keys=True)
    input_hash = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()
    metadata["input_sha256"] = input_hash
    input_path.write_text(input_text, encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result_path = task_dir / f"{task.task_id}.result.json"
    if result_path.exists() and not force:
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if existing.get("input_sha256") == input_hash and existing.get("success"):
            if (
                existing.get("force_vectors_eV_per_A") is None
                or existing.get("qe_wall_seconds") is None
            ) and output_path.exists():
                existing = _parse_output(
                    output_path.read_text(encoding="utf-8", errors="replace"),
                    metadata,
                    float(existing.get("wall_seconds_external") or 0.0),
                    int(existing.get("returncode") or 0),
                )
            else:
                existing.update(metadata)
            result_path.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"reuse {task.task_id}")
            return existing
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    print(f"run {task.task_id}")
    start = time.perf_counter()
    with input_path.open("rb") as input_handle, output_path.open("wb") as output_handle:
        completed = subprocess.run(command, stdin=input_handle, stdout=output_handle, stderr=subprocess.STDOUT, check=False)
    elapsed = time.perf_counter() - start
    output_text = output_path.read_text(encoding="utf-8", errors="replace")
    result = _parse_output(output_text, metadata, elapsed, completed.returncode)
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.rmtree(scratch_dir, ignore_errors=True)
    if not result["success"]:
        tail = "\n".join(output_text.splitlines()[-25:])
        raise RuntimeError(f"QE task failed: {task.task_id}\n{tail}")
    return result


def _write_summary(results: list[dict[str, Any]], suite: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    version_path = Path("/opt/qe-src/VERSION")
    qe_version = (
        version_path.read_text(encoding="utf-8").strip()
        if version_path.exists()
        else os.environ.get("QE_VERSION", "unknown")
    )
    payload = {
        "study_id": "qeguard_real_qe_case_studies_v1",
        "suite": suite,
        "qe_version": qe_version,
        "cases": results,
    }
    json_path = RESULTS_DIR / f"{suite}_raw_results.json"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    fields = [
        "task_id",
        "material",
        "structure_label",
        "nat",
        "ecutwfc_Ry",
        "ecutrho_Ry",
        "kgrid",
        "max_periodic_reciprocal_spacing_Ainv",
        "occupations",
        "degauss_Ry",
        "total_energy_eV_per_atom",
        "max_force_component_eV_per_A",
        "scf_iterations",
        "irreducible_kpoints",
        "plane_waves",
        "pw_gvectors",
        "qe_cpu_seconds",
        "qe_wall_seconds",
        "wall_seconds_external",
        "success",
    ]
    csv_path = RESULTS_DIR / f"{suite}_raw_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({field: result.get(field) for field in fields})
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the containerized QE case-study calculations.")
    parser.add_argument("--suite", choices=("smoke", "pilot", "tio2"), default="smoke")
    parser.add_argument("--task", action="append", default=[], help="Run only the named task; may be repeated.")
    parser.add_argument("--force", action="store_true", help="Re-run successful cached tasks.")
    parser.add_argument("--list", action="store_true", help="List task identifiers and exit.")
    args = parser.parse_args()
    tasks = _tasks(args.suite)
    if args.task:
        requested = set(args.task)
        tasks = [task for task in tasks if task.task_id in requested]
        missing = requested - {task.task_id for task in tasks}
        if missing:
            raise SystemExit(f"Unknown tasks for suite {args.suite}: {sorted(missing)}")
    if args.list:
        for task in tasks:
            print(task.task_id)
        return 0
    pseudos = _load_pseudos()
    results = [_run_task(task, pseudos, force=args.force) for task in tasks]
    _write_summary(results, args.suite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
