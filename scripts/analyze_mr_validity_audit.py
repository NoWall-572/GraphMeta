"""Analyze completed MR validity human annotation sheets."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


VALID_LABELS = {"0", "1"}


def _normalize_label(value: Any) -> str:
    text = str(value if value is not None else "").strip().lower()
    if text in {"1", "true", "yes", "y", "valid", "preserved"}:
        return "1"
    if text in {"0", "false", "no", "n", "invalid", "not_preserved"}:
        return "0"
    return ""


def _read_rows(path: str | Path) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _cohen_kappa(labels_a: List[str], labels_b: List[str]) -> float | None:
    pairs = [(a, b) for a, b in zip(labels_a, labels_b) if a in VALID_LABELS and b in VALID_LABELS]
    if not pairs:
        return None
    total = len(pairs)
    observed = sum(1 for a, b in pairs if a == b) / total
    counts_a = Counter(a for a, _ in pairs)
    counts_b = Counter(b for _, b in pairs)
    expected = sum((counts_a[label] / total) * (counts_b[label] / total) for label in VALID_LABELS)
    if math.isclose(1.0 - expected, 0.0):
        return 1.0 if math.isclose(observed, 1.0) else None
    return (observed - expected) / (1.0 - expected)


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def analyze(path: str | Path) -> Dict[str, Any]:
    rows = _read_rows(path)
    normalized = []
    for row in rows:
        item = dict(row)
        item["_a1"] = _normalize_label(row.get("semantics_preserved_annotator_1", ""))
        item["_a2"] = _normalize_label(row.get("semantics_preserved_annotator_2", ""))
        item["_adj"] = _normalize_label(row.get("adjudicated_label", ""))
        normalized.append(item)

    a1_filled = sum(1 for row in normalized if row["_a1"] in VALID_LABELS)
    a2_filled = sum(1 for row in normalized if row["_a2"] in VALID_LABELS)
    adj_filled = sum(1 for row in normalized if row["_adj"] in VALID_LABELS)
    double_labeled = [row for row in normalized if row["_a1"] in VALID_LABELS and row["_a2"] in VALID_LABELS]
    disagreements = [row for row in double_labeled if row["_a1"] != row["_a2"]]
    adjudicated = [row for row in normalized if row["_adj"] in VALID_LABELS]
    valid_final = sum(1 for row in adjudicated if row["_adj"] == "1")

    by_mr: Dict[str, Dict[str, Any]] = {}
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in normalized:
        grouped[str(row.get("mr_type", "unknown"))].append(row)
    for mr, items in sorted(grouped.items()):
        mr_double = [row for row in items if row["_a1"] in VALID_LABELS and row["_a2"] in VALID_LABELS]
        mr_disagree = [row for row in mr_double if row["_a1"] != row["_a2"]]
        mr_adj = [row for row in items if row["_adj"] in VALID_LABELS]
        mr_valid = sum(1 for row in mr_adj if row["_adj"] == "1")
        by_mr[mr] = {
            "sampled_pairs": len(items),
            "double_labeled": len(mr_double),
            "disagreements": len(mr_disagree),
            "disagreement_rate": _rate(len(mr_disagree), len(mr_double)),
            "adjudicated": len(mr_adj),
            "valid": mr_valid,
            "invalid": len(mr_adj) - mr_valid,
            "validity_rate": _rate(mr_valid, len(mr_adj)),
            "cohen_kappa": _cohen_kappa([row["_a1"] for row in mr_double], [row["_a2"] for row in mr_double]),
        }

    complete = bool(rows) and a1_filled == len(rows) and a2_filled == len(rows) and adj_filled == len(rows)
    return {
        "input_csv": str(path),
        "completed": complete,
        "rows": len(rows),
        "annotator_1_filled": a1_filled,
        "annotator_2_filled": a2_filled,
        "adjudicated_filled": adj_filled,
        "double_labeled": len(double_labeled),
        "disagreements": len(disagreements),
        "initial_disagreement_rate": _rate(len(disagreements), len(double_labeled)),
        "cohen_kappa": _cohen_kappa([row["_a1"] for row in double_labeled], [row["_a2"] for row in double_labeled]),
        "adjudicated_valid": valid_final,
        "adjudicated_invalid": len(adjudicated) - valid_final,
        "validity_rate": _rate(valid_final, len(adjudicated)),
        "by_mr": by_mr,
        "invalid_reasons": dict(Counter(str(row.get("invalid_reason", "")).strip() for row in normalized if str(row.get("invalid_reason", "")).strip())),
    }


def _metric(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _write_markdown(report: Dict[str, Any], output_md: Path) -> None:
    lines = ["# MR Validity Human Annotation Report", ""]
    lines.append(f"- Input CSV: `{report['input_csv']}`")
    lines.append(f"- Completed: `{report['completed']}`")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("| --- | ---: |")
    lines.append(f"| Rows | {report['rows']} |")
    lines.append(f"| Annotator 1 filled | {report['annotator_1_filled']} |")
    lines.append(f"| Annotator 2 filled | {report['annotator_2_filled']} |")
    lines.append(f"| Adjudicated filled | {report['adjudicated_filled']} |")
    lines.append(f"| Double-labeled pairs | {report['double_labeled']} |")
    lines.append(f"| Initial disagreements | {report['disagreements']} |")
    lines.append(f"| Initial disagreement rate | {_metric(report['initial_disagreement_rate'])} |")
    lines.append(f"| Cohen's kappa | {_metric(report['cohen_kappa'])} |")
    lines.append(f"| Final valid pairs | {report['adjudicated_valid']} |")
    lines.append(f"| Final invalid pairs | {report['adjudicated_invalid']} |")
    lines.append(f"| Final validity rate | {_metric(report['validity_rate'])} |")
    lines.append("")
    lines.append("## By MR")
    lines.append("")
    lines.append("| MR | Sampled | Double-Labeled | Disagreements | Kappa | Valid | Invalid | Validity Rate |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for mr, row in report["by_mr"].items():
        lines.append(
            f"| `{mr}` | {row['sampled_pairs']} | {row['double_labeled']} | {row['disagreements']} | "
            f"{_metric(row['cohen_kappa'])} | {row['valid']} | {row['invalid']} | {_metric(row['validity_rate'])} |"
        )
    if report.get("invalid_reasons"):
        lines.append("")
        lines.append("## Invalid Reasons")
        lines.append("")
        lines.append("| Reason | Count |")
        lines.append("| --- | ---: |")
        for reason, count in sorted(report["invalid_reasons"].items(), key=lambda item: (-item[1], item[0])):
            lines.append(f"| `{reason}` | {count} |")
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-csv", type=str, default="data/output/experiments/mr_validity_audit_sample.csv")
    parser.add_argument("--output-json", type=str, default="data/output/experiments/mr_validity_human_report.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/mr_validity_human_report.md")
    args = parser.parse_args()

    report = analyze(args.audit_csv)
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")
    _write_markdown(report, Path(args.output_md))
    print(f"Wrote MR validity JSON to {output_json}.")
    print(f"Wrote MR validity Markdown to {args.output_md}.")
    print(f"completed={report['completed']}")
    print(f"cohen_kappa={_metric(report['cohen_kappa'])}")
    print(f"validity_rate={_metric(report['validity_rate'])}")


if __name__ == "__main__":
    main()
