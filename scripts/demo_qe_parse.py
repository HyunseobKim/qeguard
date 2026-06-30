from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qe_guarded_reuse.parsing import build_summary, parse_qe_stdout, parse_qe_xml


SAMPLE_STDOUT = """
calculation = 'scf'
kinetic-energy cutoff = 50 Ry
charge density cutoff = 400 Ry
K_POINTS automatic
4 4 2 0 0 0
smearing = 'gaussian'
degauss = 0.01
!    total energy              =   -1047.38541174 Ry
convergence has been achieved in 11 iterations
the Fermi energy is    7.40 ev
Exchange-correlation = PBE
"""

SAMPLE_XML = """<?xml version="1.0"?>
<root units="eV">
  <output>
    <calculation>scf</calculation>
    <atomic_structure alat="7.15">
      <cell>
        <a1>7.15 0.00 0.00</a1>
        <a2>0.00 7.15 0.00</a2>
        <a3>0.00 0.00 9.50</a3>
      </cell>
      <atomic_positions>
        <atom name="Ti">0.00 0.00 0.00</atom>
        <atom name="Ti">3.57 3.57 4.75</atom>
        <atom name="O">1.78 1.78 1.18</atom>
        <atom name="O">5.36 5.36 5.93</atom>
        <atom name="O">1.78 5.36 3.56</atom>
        <atom name="O">5.36 1.78 8.31</atom>
      </atomic_positions>
    </atomic_structure>
    <ks_energies>
      <eigenvalues units="eV">-6.0 -3.1 -1.2 1.8 3.4</eigenvalues>
      <occupations>1 1 1 0 0</occupations>
    </ks_energies>
    <convergence_achieved>true</convergence_achieved>
    <n_scf_steps>11</n_scf_steps>
  </output>
</root>
"""


def _write_json(payload: Dict[str, Any], output: Optional[Path]) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if output is None:
        print(text)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text + "\n", encoding="utf-8")
    print(f"Wrote {output}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run a minimal QE parsing demo.")
    parser.add_argument("--output", type=Path, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="qe-parse-demo-") as tmp_dir:
        xml_path = Path(tmp_dir) / "pwscf.xml"
        xml_path.write_text(SAMPLE_XML, encoding="utf-8")
        stdout_data = parse_qe_stdout(SAMPLE_STDOUT)
        xml_data = parse_qe_xml(str(xml_path))
        summary = build_summary(stdout_data, xml_data)

    _write_json(
        {
            "demo": "qe_parse",
            "calculation": summary["calculation"],
            "structure_descriptors": summary["structure"]["descriptors"],
            "scf_result": summary["scf_result"],
            "electronic_structure": summary["electronic_structure"],
        },
        args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
