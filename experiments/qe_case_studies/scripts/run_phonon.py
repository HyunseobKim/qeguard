from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from run_study import (
    RESULTS_DIR,
    ROOT,
    Task,
    _duration_seconds,
    _input_text,
    _load_pseudos,
    _structures,
)


WORK_DIR = ROOT / "work"
CUTOFF_SCALES = (0.6, 0.8, 1.0, 1.2, 1.4)
DYNMAT = "/opt/qe-src/bin/dynmat.x"


def _command(executable: str) -> list[str]:
    processes = max(1, int(os.environ.get("QE_MPI_PROCS", "1")))
    if processes == 1:
        return [executable]
    return ["mpirun", "--allow-run-as-root", "-np", str(processes), executable]


def _timing(text: str, label: str) -> float | None:
    matches = re.findall(
        rf"{label}\s*:\s*.*?\s+CPU\s+(.*?)\s+WALL",
        text,
        flags=re.IGNORECASE,
    )
    return _duration_seconds(matches[-1]) if matches else None


def _apply_acoustic_sum_rule(dyn_path: Path, task_dir: Path, task_id: str) -> dict[str, Any]:
    input_path = task_dir / f"{task_id}.dynmat.in"
    output_path = task_dir / f"{task_id}.dynmat.out"
    input_path.write_text(
        "\n".join(
            (
                "&INPUT",
                f"  fildyn = '{dyn_path.as_posix()}'",
                "  asr = 'simple'",
                "/",
                "",
            )
        ),
        encoding="utf-8",
    )
    with input_path.open("rb") as source, output_path.open("wb") as target:
        completed = subprocess.run(
            [DYNMAT],
            stdin=source,
            stdout=target,
            stderr=subprocess.STDOUT,
            check=False,
        )
    output = output_path.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(
        r"omega\(.*?=\s*[-+0-9.Ee]+\s*\[THz\]\s*=\s*([-+0-9.Ee]+)\s*\[cm-1\]",
        output,
        flags=re.IGNORECASE,
    )
    if not matches:
        matches = re.findall(
            r"^\s*\d+\s+([-+0-9.Ee]+)\s+[-+0-9.Ee]+\s+[-+0-9.Ee]+\s*$",
            output,
            flags=re.MULTILINE,
        )
    frequencies = [float(value) for value in matches]
    if completed.returncode != 0 or not frequencies:
        raise RuntimeError(
            f"dynmat.x ASR postprocessing failed for {task_id}\n"
            + "\n".join(output.splitlines()[-25:])
        )
    return {
        "asr": "simple",
        "asr_gamma_frequencies_cm-1": frequencies,
        "max_abs_asr_acoustic_frequency_cm-1": max(abs(value) for value in frequencies[:3]),
        "max_asr_optical_frequency_cm-1": max(frequencies[3:]),
    }


def _run(scale: float, pseudos: dict[str, Any], *, force: bool) -> dict[str, Any]:
    suffix = f"{scale:.1f}"
    task_id = f"si_gamma_phonon_ecut_{suffix}"
    task = Task(
        task_id,
        _structures()["si_primitive"],
        scale,
        (12, 12, 12),
        "fixed",
        tags=("phonon", "cutoff"),
        scientific_objective="phonons",
    )
    task_dir = WORK_DIR / task_id
    scratch_dir = Path("/tmp/qeguard_phonon") / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    scf_input, metadata = _input_text(task, pseudos, scratch_dir)
    scf_input = scf_input.replace("disk_io = 'none'", "disk_io = 'low'")
    dyn_path = task_dir / f"{task_id}.dyn"
    ph_input = "\n".join(
        (
            "&INPUTPH",
            "  tr2_ph = 1.0d-14",
            f"  prefix = '{task_id}'",
            f"  outdir = '{scratch_dir.as_posix()}'",
            f"  fildyn = '{dyn_path.as_posix()}'",
            "  ldisp = .false.",
            "  trans = .true.",
            "  epsil = .false.",
            "/",
            "0.0 0.0 0.0",
            "",
        )
    )
    scf_command = _command("pw.x")
    ph_command = _command("ph.x")
    signature = {
        "scf_command": scf_command,
        "ph_command": ph_command,
        "omp_threads": int(os.environ.get("OMP_NUM_THREADS", "1")),
    }
    input_hash = hashlib.sha256(
        (scf_input + "\n---PH---\n" + ph_input + json.dumps(signature, sort_keys=True)).encode(
            "utf-8"
        )
    ).hexdigest()
    result_path = task_dir / f"{task_id}.result.json"
    if result_path.exists() and not force:
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if existing.get("input_sha256") == input_hash and existing.get("success"):
            if not existing.get("asr_gamma_frequencies_cm-1"):
                existing.update(_apply_acoustic_sum_rule(dyn_path, task_dir, task_id))
                result_path.write_text(
                    json.dumps(existing, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            print(f"reuse {task_id}")
            return existing

    scf_input_path = task_dir / f"{task_id}.scf.in"
    ph_input_path = task_dir / f"{task_id}.ph.in"
    scf_output_path = task_dir / f"{task_id}.scf.out"
    ph_output_path = task_dir / f"{task_id}.ph.out"
    scf_input_path.write_text(scf_input, encoding="utf-8")
    ph_input_path.write_text(ph_input, encoding="utf-8")
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    print(f"run {task_id}")
    started = time.perf_counter()
    with scf_input_path.open("rb") as source, scf_output_path.open("wb") as target:
        scf_completed = subprocess.run(
            scf_command,
            stdin=source,
            stdout=target,
            stderr=subprocess.STDOUT,
            check=False,
        )
    scf_elapsed = time.perf_counter() - started
    scf_text = scf_output_path.read_text(encoding="utf-8", errors="replace")
    if scf_completed.returncode != 0 or "JOB DONE." not in scf_text:
        raise RuntimeError(f"SCF failed for {task_id}\n" + "\n".join(scf_text.splitlines()[-25:]))

    started = time.perf_counter()
    with ph_input_path.open("rb") as source, ph_output_path.open("wb") as target:
        ph_completed = subprocess.run(
            ph_command,
            stdin=source,
            stdout=target,
            stderr=subprocess.STDOUT,
            check=False,
        )
    ph_elapsed = time.perf_counter() - started
    ph_text = ph_output_path.read_text(encoding="utf-8", errors="replace")
    frequency_matches = re.findall(
        r"freq\s*\(\s*\d+\s*\)\s*=\s*[-+0-9.Ee]+\s*\[THz\]\s*=\s*([-+0-9.Ee]+)\s*\[cm-1\]",
        ph_text,
        flags=re.IGNORECASE,
    )
    frequencies = [float(value) for value in frequency_matches]
    success = ph_completed.returncode == 0 and "JOB DONE." in ph_text and bool(frequencies)
    result = {
        **metadata,
        "input_sha256": input_hash,
        "execution_signature": signature,
        "success": success,
        "scf_returncode": scf_completed.returncode,
        "ph_returncode": ph_completed.returncode,
        "scf_wall_seconds_external": scf_elapsed,
        "ph_wall_seconds_external": ph_elapsed,
        "scf_qe_wall_seconds": _timing(scf_text, "PWSCF"),
        "ph_qe_wall_seconds": _timing(ph_text, "PHONON"),
        "gamma_frequencies_cm-1": frequencies,
        "max_gamma_frequency_cm-1": max(frequencies) if frequencies else None,
    }
    result.update(_apply_acoustic_sum_rule(dyn_path, task_dir, task_id))
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.rmtree(scratch_dir, ignore_errors=True)
    if not success:
        raise RuntimeError(f"ph.x failed for {task_id}\n" + "\n".join(ph_text.splitlines()[-30:]))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the small Si Gamma-point DFPT cutoff study.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    pseudos = _load_pseudos()
    results = [_run(scale, pseudos, force=args.force) for scale in CUTOFF_SCALES]
    reference = results[-1]
    reference_frequencies = reference["asr_gamma_frequencies_cm-1"]
    for row in results:
        frequencies = row["asr_gamma_frequencies_cm-1"]
        row["max_frequency_error_cm-1"] = max(
            abs(float(left) - float(right))
            for left, right in zip(frequencies, reference_frequencies)
        )
        row["passes_2_cm-1"] = row["max_frequency_error_cm-1"] <= 2.0
    payload = {
        "study_id": "qeguard_si_gamma_phonon_v1",
        "qe_version": os.environ.get("QE_VERSION", "unknown"),
        "reference_task_id": reference["task_id"],
        "absolute_tolerance_cm-1": 2.0,
        "cases": results,
    }
    output_path = RESULTS_DIR / "si_phonon_results.json"
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
