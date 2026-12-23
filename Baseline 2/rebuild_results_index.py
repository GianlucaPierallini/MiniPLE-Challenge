#!/usr/bin/env python3
"""Regenerate the results index from preserved JSONL logs; never train."""
import csv
import json
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parent
result_root = root / "results"
records = []
for path in sorted(result_root.rglob("metrics.jsonl")):
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    start = next((r for r in rows if r.get("event") == "start"), {})
    complete = next((r for r in reversed(rows) if r.get("event") == "complete"), {})
    val = next((r for r in reversed(rows) if r.get("event") == "validation"), {})
    args = start.get("args", {})
    rel = path.relative_to(result_root)
    category = rel.parts[0]
    if category == "soft_mtp" and ("diagnostic" in rel.parts[1] or "smoke" in rel.parts[1]):
        category = "diagnostic"
    records.append({
        "category": category, "run": str(rel.parent),
        "seed": args.get("seed"), "tokens": complete.get("tokens"),
        "completed": bool(complete), "validation_step": val.get("step"),
        "validation_tokens_at_step": val.get("tokens"),
        "validation_ce": val.get("loss"), "perplexity": val.get("perplexity"),
        "mtp_weight": args.get("mtp_weight"), "mtp_final_weight": args.get("mtp_final_weight"),
        "mtp_objective": args.get("mtp_objective"),
        "local_window": args.get("local_window"), "micro_batch": args.get("micro_batch"),
        "grad_accum": args.get("grad_accum"), "log": str(path.relative_to(root)),
    })
if not records:
    raise SystemExit("No metric logs found")
out = result_root / "index.csv"
with out.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
pilots = [r for r in records if r["category"] in {"pilots","remote","soft_mtp"}]
counts = Counter(r["category"] for r in pilots if r["completed"])
total = sum(r["tokens"] or 0 for r in pilots if r["completed"])
print(f"Completed pilot runs: {sum(counts.values())} ({dict(counts)})")
print(f"Ordinary pilot tokens: {total:,}")
print(f"Index entries (including diagnostics and final training): {len(records)}")
if not (counts == {"pilots":56, "remote":2, "soft_mtp":7}
        and len(pilots) == 65 and total == 1208483840
        and any(r["category"] == "final_3b" and r["tokens"] == 2999910400 for r in records)):
    raise SystemExit("Pilot/final ledger differs from expected: inspect results before submission.")
