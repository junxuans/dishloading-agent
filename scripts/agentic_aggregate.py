"""Aggregate agentic sessions (out/agentic/*.json) into the per-arm table of EVAL.md.

    python scripts/agentic_aggregate.py [--dir out/agentic] [--glob '*_s*_r*.json'] [--json out/agentic/summary.json]

Per (agent, arm): sessions, succeeded within the cap, median model calls to success over ALL sessions with censored
sessions counted as +inf (so the median is "> cap" when half or more are censored) with a percentile bootstrap CI
(sessions resampled, 2000 draws), the median over successful sessions only, and medians of robot tool calls,
placement attempts and judge rejections (to success for successful sessions, whole session for censored ones),
total tokens and estimated cost.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def med(x):
    x = [v for v in x if v is not None]
    return float(np.median(x)) if x else None


def boot_median(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return None, None
    rng = np.random.default_rng(seed)
    meds = np.median(x[rng.integers(0, len(x), size=(n, len(x)))], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def fmt(v, cap=None):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if np.isinf(v) or (cap is not None and v > cap):
        return f">{cap}" if cap else "inf"
    return f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "out" / "agentic")
    ap.add_argument("--glob", default="*.json")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    rows = []
    for p in sorted(args.dir.glob(args.glob)):
        try:
            r = json.loads(p.read_text())
        except ValueError:
            continue
        if isinstance(r, dict) and "arm" in r and "model_calls_total" in r:
            rows.append(r)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["agent"], r["arm"])].append(r)
    table = []
    for (agent, arm), rs in sorted(groups.items()):
        cap = max(r["cap"] for r in rs)
        # censored = cap + 1 (any value above the cap), printed as ">cap"
        calls = [r["model_calls_to_success"] if r["success"] else cap + 1 for r in rs]
        lo, hi = boot_median(calls)

        def per(key_succ, key_all):
            return [r[key_succ] if r["success"] else (r["service"] or {}).get(key_all) for r in rs]
        out = dict(agent=agent, arm=arm, sessions=len(rs), succeeded=sum(r["success"] for r in rs), cap=cap,
                   median_calls=med(calls), ci=(lo, hi),
                   median_calls_successful=med([r["model_calls_to_success"] for r in rs if r["success"]]),
                   median_tool_calls=med(per("robot_tool_calls_to_success", "tool_calls")),
                   median_placements=med(per("placement_attempts_to_success", "placement_attempts")),
                   median_rejections=med(per("judge_rejections_to_success", "judge_rejections")),
                   median_tokens=med([(r["tokens"] or {}).get("total_input", 0) + (r["tokens"] or {}).get("output", 0)
                                      for r in rs]),
                   total_cost_usd=sum((r["tokens"] or {}).get("est_cost_usd") or 0.0 for r in rs),
                   seeds=sorted({r["seed"] for r in rs}))
        table.append(out)
    hdr = ("| agent | arm | sessions | succeeded within cap | median model calls to success (95% CI) | "
           "median over successes | median robot tool calls | median placements | median judge rejections | "
           "median tokens | cost (USD) |")
    print(hdr)
    print("|" + "|".join(["---"] * (hdr.count("|") - 1)) + "|")
    for t in table:
        ci = f"[{fmt(t['ci'][0], t['cap'])}, {fmt(t['ci'][1], t['cap'])}]" if t["ci"][0] is not None else ""
        print(f"| {t['agent']} | {t['arm']} | {t['sessions']} | {t['succeeded']}/{t['sessions']} | "
              f"{fmt(t['median_calls'], t['cap'])} {ci} | {fmt(t['median_calls_successful'])} | "
              f"{fmt(t['median_tool_calls'])} | {fmt(t['median_placements'])} | {fmt(t['median_rejections'])} | "
              f"{fmt(t['median_tokens'])} | {t['total_cost_usd']:.2f} |")
    if args.json:
        clean = lambda v: None if isinstance(v, float) and np.isinf(v) else v  # noqa: E731
        args.json.write_text(json.dumps([{k: (tuple(map(clean, v)) if isinstance(v, tuple) else clean(v))
                                          for k, v in t.items()} for t in table], indent=1))


if __name__ == "__main__":
    main()
