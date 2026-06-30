import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from qe_guarded_reuse.paths import BENCHMARK_DATA_DIR, BENCHMARK_DIR, DOCS_DIR
from qe_guarded_reuse.retrieval import SqliteQeKnowledgeStore
from qe_guarded_reuse.cli.qe_knowledge_benchmark import (
    _bootstrap_retrieval_metrics,
    _ensure_unique_case_ids,
    _evaluate_family_holdout,
    _evaluate_mode,
    _load_cases_from_json,
    _normalize_family_filter,
    _parse_csv_tokens,
    _parse_top_k_values,
    _prepare_records,
)


DEFAULT_STRUCTURE_MODES: Sequence[str] = (
    "formula_only",
    "formula_volume",
    "local_symmetry",
    "local_fingerprint",
    "local_symmetry_fingerprint",
    "structure_only_core",
    "local_descriptor",
    "full_structure_aware",
)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a structure-retrieval-focused QE benchmark package with ablations, "
            "family holdout, and a markdown summary."
        ),
    )
    parser.add_argument(
        "--cases-json",
        default=str(BENCHMARK_DATA_DIR / "public_mini_polymorph_v2_candidate_617f.json"),
        help="Benchmark cases JSON path.",
    )
    parser.add_argument(
        "--output-json",
        default=str(BENCHMARK_DIR / "public_mini_polymorph_structure_package.json"),
        help="Output JSON path.",
    )
    parser.add_argument(
        "--report-md",
        default=str(DOCS_DIR / "qe_structure_retrieval_package.md"),
        help="Output markdown report path.",
    )
    parser.add_argument(
        "--top-k",
        default="1,3,5",
        help="Comma-separated top-k values. Default: 1,3,5",
    )
    parser.add_argument(
        "--modes",
        default=",".join(DEFAULT_STRUCTURE_MODES),
        help="Comma-separated benchmark modes to run.",
    )
    parser.add_argument(
        "--family-holdout-folds",
        type=int,
        default=3,
        help="Deterministic family-holdout fold count. Default: 3",
    )
    parser.add_argument(
        "--query-families",
        help="Optional comma-separated family filter for retrieval queries.",
    )
    parser.add_argument(
        "--exclude-query-families",
        help="Optional comma-separated family exclusion filter for retrieval queries.",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=5000,
        help="Query-level bootstrap resamples for retrieval headline metrics. Default: 5000",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=7,
        help="Random seed for retrieval bootstrap reporting. Default: 7",
    )
    return parser


def _format_float(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "0.000"


def _summarize_headline(results: Dict[str, Any]) -> Dict[str, Any]:
    metrics = results.get("metrics") if isinstance(results.get("metrics"), dict) else {}
    formula_only = metrics.get("formula_only") if isinstance(metrics.get("formula_only"), dict) else {}
    structure_only = (
        metrics.get("structure_only_core")
        if isinstance(metrics.get("structure_only_core"), dict)
        else {}
    )
    workflow_aware = (
        metrics.get("full_structure_aware")
        if isinstance(metrics.get("full_structure_aware"), dict)
        else {}
    )
    holdout = results.get("family_holdout_evaluation")
    weighted = holdout.get("weighted_average") if isinstance(holdout, dict) else {}
    holdout_structure = (
        weighted.get("structure_only_core")
        if isinstance(weighted.get("structure_only_core"), dict)
        else {}
    )

    same_poly_gain = float(structure_only.get("same_polymorph_accuracy") or 0.0) - float(
        formula_only.get("same_polymorph_accuracy") or 0.0
    )
    hard_fp_drop = float(formula_only.get("hard_negative_fp_rate") or 0.0) - float(
        structure_only.get("hard_negative_fp_rate") or 0.0
    )
    workflow_gap = float(structure_only.get("same_polymorph_accuracy") or 0.0) - float(
        workflow_aware.get("same_polymorph_accuracy") or 0.0
    )

    return {
        "same_polymorph_gain_vs_formula_only": round(same_poly_gain, 6),
        "hard_negative_fp_drop_vs_formula_only": round(hard_fp_drop, 6),
        "same_polymorph_gap_vs_full_structure_aware": round(workflow_gap, 6),
        "family_holdout_structure_only_core": {
            "top1_accuracy": float(holdout_structure.get("top1_accuracy") or 0.0),
            "same_polymorph_accuracy": float(
                holdout_structure.get("same_polymorph_accuracy") or 0.0
            ),
            "hard_negative_fp_rate": float(
                holdout_structure.get("hard_negative_fp_rate") or 0.0
            ),
            "mrr": float(holdout_structure.get("mrr") or 0.0),
        },
    }


def _render_metrics_table(results: Dict[str, Any]) -> str:
    metrics = results.get("metrics") if isinstance(results.get("metrics"), dict) else {}
    lines = [
        "| Mode | Top-1 | Same-Polymorph | Hard-Neg FP | MRR |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for mode in results.get("mode_order") or []:
        mode_metrics = metrics.get(mode) if isinstance(metrics.get(mode), dict) else {}
        lines.append(
            "| "
            f"`{mode}` | {_format_float(mode_metrics.get('top1_accuracy'))} | "
            f"{_format_float(mode_metrics.get('same_polymorph_accuracy'))} | "
            f"{_format_float(mode_metrics.get('hard_negative_fp_rate'))} | "
            f"{_format_float(mode_metrics.get('mrr'))} |"
        )
    return "\n".join(lines)


def _render_holdout_table(results: Dict[str, Any]) -> str:
    holdout = results.get("family_holdout_evaluation")
    weighted = holdout.get("weighted_average") if isinstance(holdout, dict) else {}
    if not isinstance(weighted, dict) or not weighted:
        return "_Not run._"

    lines = [
        "| Mode | Top-1 | Same-Polymorph | Hard-Neg FP | MRR |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for mode in results.get("mode_order") or []:
        mode_metrics = weighted.get(mode) if isinstance(weighted.get(mode), dict) else {}
        lines.append(
            "| "
            f"`{mode}` | {_format_float(mode_metrics.get('top1_accuracy'))} | "
            f"{_format_float(mode_metrics.get('same_polymorph_accuracy'))} | "
            f"{_format_float(mode_metrics.get('hard_negative_fp_rate'))} | "
            f"{_format_float(mode_metrics.get('mrr'))} |"
        )
    return "\n".join(lines)


def _render_worst_families(results: Dict[str, Any], limit: int = 5) -> str:
    metrics = results.get("metrics") if isinstance(results.get("metrics"), dict) else {}
    structure_only = (
        metrics.get("structure_only_core")
        if isinstance(metrics.get("structure_only_core"), dict)
        else {}
    )
    families = structure_only.get("worst_families") if isinstance(structure_only, dict) else []
    if not isinstance(families, list) or not families:
        return "_No family difficulty summary available._"

    lines = [
        "| Family | Queries | Same-Polymorph | Hard-Neg FP | Top-1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for item in families[: max(1, int(limit))]:
        if not isinstance(item, dict):
            continue
        lines.append(
            "| "
            f"{str(item.get('family') or 'unknown')} | "
            f"{int(item.get('query_count') or 0)} | "
            f"{_format_float(item.get('same_polymorph_accuracy'))} | "
            f"{_format_float(item.get('hard_negative_fp_rate'))} | "
            f"{_format_float(item.get('top1_accuracy'))} |"
        )
    return "\n".join(lines)


def _render_bootstrap_table(results: Dict[str, Any]) -> str:
    bootstrap = results.get("retrieval_bootstrap")
    metrics = bootstrap.get("metrics") if isinstance(bootstrap, dict) else {}
    if not isinstance(metrics, dict) or not metrics:
        return "_Not run._"

    lines = [
        "| Mode | Top-1 95% CI | Same-Polymorph 95% CI | Hard-Neg FP 95% CI | MRR 95% CI |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for mode in results.get("mode_order") or []:
        headline = (metrics.get(mode) or {}).get("headline_metrics") or {}
        top1 = headline.get("top1_accuracy") or {}
        same_poly = headline.get("same_polymorph_accuracy") or {}
        hard_fp = headline.get("hard_negative_fp_rate") or {}
        mrr = headline.get("mrr") or {}
        lines.append(
            "| "
            f"`{mode}` | "
            f"{_format_float(top1.get('lower'))}-{_format_float(top1.get('upper'))} | "
            f"{_format_float(same_poly.get('lower'))}-{_format_float(same_poly.get('upper'))} | "
            f"{_format_float(hard_fp.get('lower'))}-{_format_float(hard_fp.get('upper'))} | "
            f"{_format_float(mrr.get('lower'))}-{_format_float(mrr.get('upper'))} |"
        )
    return "\n".join(lines)


def _render_takeaways(results: Dict[str, Any]) -> str:
    headline = results.get("headline") if isinstance(results.get("headline"), dict) else {}
    structure_holdout = (
        headline.get("family_holdout_structure_only_core")
        if isinstance(headline.get("family_holdout_structure_only_core"), dict)
        else {}
    )
    return "\n".join(
        [
            "- "
            "The main retrieval gain should be read as a structure-task effect, not as a workflow-metadata effect.",
            "- "
            "`local_symmetry` already captures most of the polymorph signal, while the compact fingerprint closes the remaining gap.",
            "- "
            f"`structure_only_core` improves same-polymorph accuracy by "
            f"{_format_float(headline.get('same_polymorph_gain_vs_formula_only'))} "
            "over `formula_only` while lowering same-formula hard-negative FP by "
            f"{_format_float(headline.get('hard_negative_fp_drop_vs_formula_only'))}.",
            "- "
            f"`full_structure_aware` trails `structure_only_core` by "
            f"{_format_float(headline.get('same_polymorph_gap_vs_full_structure_aware'))} "
            "same-polymorph accuracy, supporting score separation between structure retrieval and operational search.",
            "- "
            f"Query-family-fold weighted average for `structure_only_core`: "
            f"top-1={_format_float(structure_holdout.get('top1_accuracy'))}, "
            f"same-polymorph={_format_float(structure_holdout.get('same_polymorph_accuracy'))}, "
            f"hard-neg FP={_format_float(structure_holdout.get('hard_negative_fp_rate'))}, "
            f"MRR={_format_float(structure_holdout.get('mrr'))}. This is a stability check over disjoint query-family slices, not a train/test learning split.",
        ]
    )


def _build_markdown_report(results: Dict[str, Any]) -> str:
    holdout = results.get("family_holdout_evaluation")
    fold_count = int(holdout.get("fold_count") or 0) if isinstance(holdout, dict) else 0
    family_count = int(holdout.get("family_count") or 0) if isinstance(holdout, dict) else 0
    return "\n".join(
        [
            "# QE Structure Retrieval Experiment Package",
            "",
            f"- Dataset: `{results.get('dataset')}`",
            f"- Record count: `{results.get('record_count')}`",
            f"- Query count: `{results.get('query_count')}`",
            f"- Modes: `{', '.join(results.get('mode_order') or [])}`",
            f"- Query-family stability check: `{fold_count}` folds across `{family_count}` query families",
            "",
            "## Main Table",
            "",
            _render_metrics_table(results),
            "",
            "## Query-Family Stability Check",
            "",
            _render_holdout_table(results),
            "",
            "## Query-Level Bootstrap Intervals",
            "",
            _render_bootstrap_table(results),
            "",
            "## Main Takeaways",
            "",
            _render_takeaways(results),
            "",
            "## Structure-Only Hard Families",
            "",
            _render_worst_families(results),
            "",
            "## Interpretation",
            "",
            "- `local_symmetry` and `local_fingerprint` isolate which structure signals are doing useful work.",
            "- `local_symmetry_fingerprint` and `structure_only_core` are currently identical in this package, which makes the pure-structure core easier to explain.",
            "- `local_descriptor` is retained as a legacy mixed baseline because it still blends in calculation/result terms.",
            "- `full_structure_aware` is kept as an operational contrast rather than as the main benchmark target.",
            "- The query-family stability check reweights disjoint query families against the same retrieval corpus; it should not be oversold as external generalization.",
        ]
    ).strip() + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        cases = _load_cases_from_json(Path(args.cases_json))
        _ensure_unique_case_ids(cases, label="cases-json")
        top_k_values = _parse_top_k_values(str(args.top_k))
        selected_modes = [token for token in _parse_csv_tokens(args.modes) if token]
        include_families = _normalize_family_filter(_parse_csv_tokens(args.query_families))
        exclude_families = _normalize_family_filter(_parse_csv_tokens(args.exclude_query_families))
        bootstrap_resamples = max(0, int(args.bootstrap_resamples or 0))
        os.environ["QE_KNOWLEDGE_VECTOR_ENABLED"] = "false"

        with tempfile.TemporaryDirectory(prefix="qe-structure-package-") as tmp_dir:
            store = SqliteQeKnowledgeStore(str(Path(tmp_dir) / "benchmark.db"))
            records = _prepare_records(store, cases, llm_summary_mode="off")
            results: Dict[str, Any] = {
                "dataset": str(Path(args.cases_json).name),
                "record_count": len(records),
                "query_count": sum(1 for record in records.values() if bool(record.get("query"))),
                "top_k_values": top_k_values,
                "mode_order": selected_modes,
                "query_family_filters": {
                    "include": sorted(include_families) if include_families else [],
                    "exclude": sorted(exclude_families) if exclude_families else [],
                },
                "metrics": {
                    mode: _evaluate_mode(
                        mode,
                        records,
                        top_k_values,
                        include_families=include_families,
                        exclude_families=exclude_families,
                    )
                    for mode in selected_modes
                },
            }
            if int(args.family_holdout_folds or 0) >= 2:
                results["family_holdout_evaluation"] = _evaluate_family_holdout(
                    selected_modes,
                    records,
                    top_k_values,
                    include_families=include_families,
                    exclude_families=exclude_families,
                    fold_count=max(2, int(args.family_holdout_folds or 0)),
                )
            if bootstrap_resamples >= 1:
                results["retrieval_bootstrap"] = _bootstrap_retrieval_metrics(
                    results["metrics"],
                    selected_modes,
                    top_k_values,
                    resamples=bootstrap_resamples,
                    seed=int(args.bootstrap_seed),
                )
            results["headline"] = _summarize_headline(results)
    except Exception as exc:
        print(f"QE structure retrieval package failed: {exc}", file=sys.stderr)
        return 1

    output_json_path = Path(args.output_json)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    report_md_path = Path(args.report_md)
    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.write_text(_build_markdown_report(results), encoding="utf-8")

    print(f"wrote json report to {output_json_path}")
    print(f"wrote markdown report to {report_md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
