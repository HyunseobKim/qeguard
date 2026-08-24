from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from run_study import RESULTS_DIR, ROOT, Task, _input_text, _load_pseudos, _parse_output, _structures


def main() -> int:
    task_id = "si_nonconverged_maxstep1_trap"
    task = Task(
        task_id,
        _structures()["si_primitive"],
        1.0,
        (12, 12, 12),
        "fixed",
        tags=("adversarial", "nonconverged"),
    )
    task_dir = ROOT / "work" / task_id
    scratch_dir = Path("/tmp/qeguard_nonconverged") / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    source, metadata = _input_text(task, _load_pseudos(), scratch_dir)
    source = source.replace("electron_maxstep = 120", "electron_maxstep = 1")
    source = source.replace("conv_thr = 1.0d-10", "conv_thr = 1.0d-14")
    processes = max(1, int(os.environ.get("QE_MPI_PROCS", "1")))
    command = ["pw.x"] if processes == 1 else [
        "mpirun",
        "--allow-run-as-root",
        "-np",
        str(processes),
        "pw.x",
    ]
    input_hash = hashlib.sha256(
        (source + json.dumps(command, sort_keys=True)).encode("utf-8")
    ).hexdigest()
    input_path = task_dir / f"{task_id}.in"
    output_path = task_dir / f"{task_id}.out"
    input_path.write_text(source, encoding="utf-8")
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with input_path.open("rb") as input_handle, output_path.open("wb") as output_handle:
        completed = subprocess.run(
            command,
            stdin=input_handle,
            stdout=output_handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.perf_counter() - started
    output = output_path.read_text(encoding="utf-8", errors="replace")
    parsed = _parse_output(output, metadata, elapsed, completed.returncode)
    parsed["input_sha256"] = input_hash
    parsed["expected_failure"] = "scf_nonconvergence"
    parsed["trap_observed"] = bool(parsed["convergence_not_achieved"])
    parsed["eligible_as_precedent"] = False
    if not parsed["trap_observed"]:
        raise RuntimeError("Adversarial SCF unexpectedly converged; trap was not established")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / "nonconverged_trap_result.json"
    result_path.write_text(json.dumps(parsed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.rmtree(scratch_dir, ignore_errors=True)
    print(f"wrote {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
