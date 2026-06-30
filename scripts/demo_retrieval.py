from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qe_guarded_reuse.cli.qe_knowledge_benchmark import main as benchmark_main


def _headline(payload: Dict[str, Any]) -> Dict[str, Any]:
    metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
    return {
        "demo": "retrieval",
        "dataset": payload.get("dataset"),
        "record_count": payload.get("record_count"),
        "query_count": payload.get("query_count"),
        "formula_only": metrics.get("formula_only"),
        "structure_only_core": metrics.get("structure_only_core"),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the synthetic retrieval benchmark demo.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "demo_outputs" / "synthetic_benchmark.json",
        help="Benchmark JSON output path.",
    )
    args = parser.parse_args(argv)

    os.environ["QE_KNOWLEDGE_VECTOR_ENABLED"] = "false"
    status = benchmark_main(["--output", str(args.output), "--top-k", "1,3"])
    if status != 0:
        return status
    payload = json.loads(args.output.read_text(encoding="utf-8"))
    print(json.dumps(_headline(payload), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
