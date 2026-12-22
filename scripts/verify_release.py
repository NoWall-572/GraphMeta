"""Validate the GraphMeta ISSTA artifact against saved decisions. Python 3.10+, standard library only.

Usage: python scripts/verify_release.py PATH_TO_DATASET_ROOT
No service calls, graph deserialization, model fitting or inference.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


CHECKPOINT = 'b9d134a10541a9cb39b414631512f532b5b6038f731cb12e29dcdae6fdffd825'


def check(ok, why):
    if not ok:
        raise ValueError(why)


def lines(p):
    with p.open(encoding="utf-8-sig") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def records(p, name):
    with p.open(encoding="utf-8-sig", newline="") as fp:
        values = list(csv.DictReader(fp))
    indexed = {row[name]: row for row in values}
    check(len(indexed) == len(values), "Duplicate evidence row")
    return indexed


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def main(root):
    base = root.resolve() / "data" / "version_transfer"
    checks = base / "SHA256SUMS"
    entries = {}
    for row in checks.read_text(encoding="utf8").splitlines():
        digest, rel = row.split("  ", 1)
        path = (base / rel).resolve()
        check(path.is_relative_to(base) and path.is_file() and rel not in entries, rel)
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "Changed file " + rel)
        entries[rel] = digest
    check(set(entries) == {p.relative_to(base).as_posix() for p in base.rglob("*")
                           if p.is_file() and p != checks}, "Missing or unlisted files")
    check(entries.get("v25/ssde.pt") == CHECKPOINT, "Missing or changed primary SSDE checkpoint")
    v = base / "v25"
    manifest = lines(v / "graphs/graph_manifest.jsonl")
    saved = lines(v / "predictions.jsonl")
    by_path = {r["path"]: r for r in saved}
    traces = records(base / "audit/trace_audit.csv", "trace_id")
    pairs = records(base / "audit/pair_audit.csv", "path")
    check(len(manifest) == len(by_path) == len(saved) == len(pairs) == 2762, "Incomplete snapshot")
    check(len(traces) == 1101, "Trace inventory")
    tasks = {}
    for split, spec in load(v / "splits.json")["splits"].items():
        for issue in spec["task_ids"]:
            check(issue not in tasks, "Task overlap")
            tasks[issue] = split
    check(Counter(tasks.values()) == {"train": 107, "val": 23, "test": 21}, "Split sizes")
    results = load(v / "results.json")
    threshold = results["best_threshold"]
    check(math.isclose(threshold, 0.12104041501879692), "Threshold drift")
    total = Counter()
    test = {"all": Counter(), "observed": Counter(), "generated": Counter()}
    labels, graph_files, derived, ids, used = Counter(), set(), Counter(), set(), set()
    for r in manifest:
        path = r["path"]
        check(path not in graph_files and "v25/graphs/" + path in entries, "Graph inventory")
        graph_files.add(path)
        prediction, audit = by_path.pop(path), pairs.pop(path)
        check(all(r[k] == prediction[k] for k in ("split", "label", "mr_type", "task_id",
                                                  "synthetic_anomaly", "synthetic_benign")), path)
        issue, split = r["task_id"], r["split"]
        check(tasks[issue] == split == audit["split"], "Issue assignment")
        sr, fo = r["source_trace_id"], r["followup_trace_id"]
        check(sr != fo and fo not in ids, "Repeated follow-up or self-pair")
        check(r["platform"] == "metagpt" and r["model"] == "mimo-v2.5-pro", "Wrong cohort")
        ids.add(fo)
        used.add(sr)
        source = traces[sr]
        check(source["task_id"] == issue and source["raw_line"] == audit["reference_line"]
              and source["returncode"] == "0" and source["design_pair"] == "1"
              and source["model_log"] == "1" and source["mr"] == "mr0_identity", sr)
        check(not (r["synthetic_benign"] and r["synthetic_anomaly"]), "Conflicting origin")
        if r["synthetic_benign"] or r["synthetic_anomaly"]:
            check(sr == r["base_trace_id"] and r["base_mr_type"] == "mr0_identity", "Edit lineage")
            y = int(r["synthetic_anomaly"])
            origin = "generated"
            derived[issue, y] += 1
            category = "injection" if y else "benign"
        else:
            f = traces[fo]
            used.add(fo)
            check(f["task_id"] == issue and f["mr"] == r["mr_type"] and f["model_log"] == "1"
                  and f["raw_line"] == audit["followup_line"], fo)
            y = int(f["returncode"] != "0")
            check(y or f["design_pair"] == "1", "Ineligible successful trace")
            category = "runtime" if y else "completed"
            origin = "observed"
        check(audit["category"] == category and int(audit["label"]) == y == r["label"], path)
        check(prediction["threshold"] == threshold and
              int(prediction["probability"] >= threshold) == prediction["prediction"], path)
        total[split] += 1
        labels[category] += 1
        if split == "test":
            cell = ("t" if y == prediction["prediction"] else "f") + ("p" if prediction["prediction"] else "n")
            for key in ("all", origin):
                test[key][cell] += 1
            if category == "runtime":
                check(issue == "django__django-10097" and f["returncode"] == "124", "Runtime cases")
    check(all(derived[i, 1] == 9 and derived[i, 0] == 3 for i in tasks), "Edit allocation")
    check(set(traces) == used and total == results["split_sizes"], "Missing evidence")
    check(labels == {"injection": 1359, "benign": 453, "runtime": 16, "completed": 934}, "Origins")
    stored = load(base / "comparison.json")["v25_test"]
    for key, counts in test.items():
        tp, tn, fp, fn = [counts[x] for x in ("tp", "tn", "fp", "fn")]
        ba = (tp / (tp + fn) + tn / (tn + fp)) / 2
        f1 = 2 * tp / (2 * tp + fp + fn)
        check(all(counts[x] == stored[key][x] for x in ("tp", "tn", "fp", "fn")), key)
        check(math.isclose(ba, stored[key]["balanced_accuracy"]) and math.isclose(f1, stored[key]["f1"]), key)
        if key == "all":
            check(all(counts[x] == results["test"][x] for x in ("tp", "tn", "fp", "fn")), key)
        print(f"{key:10} n={sum(counts.values())} TP={tp} TN={tn} FP={fp} FN={fn} BA={ba:.4f} F1={f1:.4f}")
    print(f"Verified {len(entries)} files, {len(tasks)} tasks, {len(traces)} recorded traces and {len(graph_files)} pairs.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    main(cli.parse_args().root)

