"""Model-call and token accounting from the agent CLI's own logs, and tool accounting from the robot service log.

* Claude Code: ``<CLAUDE_CONFIG_DIR>/projects/<slug>/*.jsonl``. One model API call = one unique assistant
  ``message.id`` (Claude Code writes one line per content block, each carrying the response's usage so far, so the
  largest count per id is kept). Same rule as RAX ``services/claude_usage.py``.
* Codex: ``<CODEX_HOME>/sessions/**/rollout-*.jsonl``. One model call = one ``event_msg`` / ``token_count`` record
  with ``info`` (RAX ``services/codex_usage.py``); usage = the last cumulative ``total_token_usage``.
* Robot service: ``calls.jsonl`` (every tool call with start/end wall clock). Model calls inferred from it are a
  LOWER bound (a model turn that only runs Bash/Read/thinks is invisible to the service): consecutive calls (MCP or
  the Python client)
  whose start is within ``BATCH_GAP_S`` of the previous call's end are one batch (parallel tool calls of one turn).
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

BATCH_GAP_S = 1.5
# USD per 1M tokens (Anthropic first-party list prices, claude-api skill cache 2026-11-03):
# input, cache write 5 min (1.25x input), cache write 1 h (2x input), cache read, output.
PRICES = {
    "claude-opus-5-5": (4.0, 5.0, 8.0, 0.20, 20.0),
    "claude-sonnet-5-5": (2.0, 2.5, 4.0, 0.10, 10.0),
    "claude-haiku-5-5": (0.10, 0.125, 0.20, 0.01, 0.50),
}


def parse_ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def claude_calls(home: Path) -> dict:
    """{id: dict(t, model, input, cache_read, cache_write_5m, cache_write_1h, output)} over every transcript."""
    seen = {}
    for path in sorted(Path(home, "projects").rglob("*.jsonl")):
        try:
            lines = path.read_bytes().splitlines()
        except OSError:
            continue
        for line in lines:
            if b'"assistant"' not in line or b'"usage"' not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            msg = row.get("message")
            if row.get("type") != "assistant" or not isinstance(msg, dict) or row.get("isApiErrorMessage"):
                continue
            u, key = msg.get("usage"), msg.get("id") or row.get("requestId")
            if not isinstance(u, dict) or msg.get("model") == "<synthetic>" or not key:
                continue
            cc = u.get("cache_creation") or {}
            w1h = int(cc.get("ephemeral_1h_input_tokens") or 0)
            w_all = int(u.get("cache_creation_input_tokens") or 0)
            vals = dict(input=int(u.get("input_tokens") or 0), cache_read=int(u.get("cache_read_input_tokens") or 0),
                        cache_write_5m=max(w_all - w1h, 0), cache_write_1h=w1h, output=int(u.get("output_tokens") or 0))
            t = parse_ts(row["timestamp"]) if row.get("timestamp") else 0.0
            prev = seen.get(key)
            if prev is None:
                seen[key] = dict(t=t, model=msg.get("model"), session=row.get("sessionId"), **vals)
            else:
                prev["t"] = min(prev["t"], t) if prev["t"] else t
                for k, v in vals.items():
                    prev[k] = max(prev[k], v)
    return seen


def codex_calls(home: Path) -> dict:
    """{index: dict(t, ...)} one per token_count event with info; usage deltas from the cumulative totals."""
    out, n = {}, 0
    for path in sorted(Path(home, "sessions").rglob("rollout-*.jsonl")):
        last, model = None, None
        try:
            lines = path.read_bytes().splitlines()
        except OSError:
            continue
        for line in lines:
            if b'"turn_context"' in line:
                try:
                    model = (json.loads(line).get("payload") or {}).get("model") or model
                except ValueError:
                    pass
                continue
            if b'"token_count"' not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            p = row.get("payload") or {}
            if row.get("type") != "event_msg" or p.get("type") != "token_count" or not p.get("info"):
                continue
            tot = (p["info"] or {}).get("total_token_usage") or {}
            cur = dict(input=int(tot.get("input_tokens") or 0), cache_read=int(tot.get("cached_input_tokens") or 0),
                       output=int(tot.get("output_tokens") or 0),
                       reasoning=int(tot.get("reasoning_output_tokens") or 0))
            d = cur if last is None else {k: cur[k] - last[k] for k in cur}
            last = cur
            out[n] = dict(t=parse_ts(row["timestamp"]) if row.get("timestamp") else 0.0, model=model,
                          input=d["input"] - d["cache_read"], cache_read=d["cache_read"], cache_write_5m=0,
                          cache_write_1h=0, output=d["output"], reasoning=d["reasoning"])
            n += 1
    return out


def agy_calls(stdouts, seen_times: Optional[dict] = None) -> dict:
    """{key: dict(t, model, input, cache_read, cache_write_5m, cache_write_1h, output, thinking)} from
    ``agy --output-format stream-json`` stdout logs. One model call = one completed ``step_update`` carrying
    a ``usage`` dict (deduped by ``(conversation_id, step_index)``)."""
    seen = {}
    seen_times = seen_times or {}
    for idx, p in enumerate(stdouts):
        path = Path(p)
        if not path.exists():
            continue
        model, cid = None, f"run_{idx}"
        try:
            lines = path.read_bytes().splitlines()
        except OSError:
            continue
        for line in lines:
            if b'"init"' not in line and b'"usage"' not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            ev = row.get("event")
            if ev == "init":
                cid = row.get("conversation_id") or cid
                model = (row.get("init") or {}).get("model") or model
                continue
            if ev != "step_update":
                continue
            su = row.get("step_update") or {}
            u = su.get("usage")
            if su.get("state") != "DONE" or not isinstance(u, dict):
                continue
            scid = su.get("conversation_id") or cid
            sidx = su.get("step_index")
            key = f"{scid}:{sidx}"
            inp = int(u.get("input_tokens") or 0)
            cr = int(u.get("cache_read_tokens") or 0)
            vals = dict(input=inp, cache_read=cr, cache_write_5m=0, cache_write_1h=0,
                        output=int(u.get("output_tokens") or 0), thinking=int(u.get("thinking_tokens") or 0))
            t = float(seen_times.get(key) or 0.0)
            prev = seen.get(key)
            if prev is None:
                seen[key] = dict(t=t, model=model, conversation_id=scid, step_index=sidx, **vals)
            else:
                if t and (not prev["t"] or t < prev["t"]):
                    prev["t"] = t
                for k, v in vals.items():
                    prev[k] = max(prev[k], v)
    return seen


def count_until(calls: dict, t_end: Optional[float]) -> int:
    if t_end is None:
        return len(calls)
    return sum(1 for c in calls.values() if c["t"] <= t_end + 1e-3)


def token_totals(calls: dict, t_end: Optional[float] = None) -> dict:
    keys = ("input", "cache_read", "cache_write_5m", "cache_write_1h", "output")
    tot = {k: 0 for k in keys}
    cost, priced = 0.0, True
    for c in calls.values():
        if t_end is not None and c["t"] > t_end + 1e-3:
            continue
        for k in keys:
            tot[k] += c.get(k, 0)
        pr = PRICES.get(c.get("model") or "")
        if pr is None:
            priced = False
            continue
        cost += (c["input"] * pr[0] + c["cache_write_5m"] * pr[1] + c["cache_write_1h"] * pr[2]
                 + c["cache_read"] * pr[3] + c["output"] * pr[4]) / 1e6
    tot["total_input"] = tot["input"] + tot["cache_read"] + tot["cache_write_5m"] + tot["cache_write_1h"]
    tot["est_cost_usd"] = round(cost, 4) if priced else None
    return tot


def service_counts(calls_path: Path, t_end: Optional[float] = None) -> dict:
    """Tool accounting from the robot service's calls.jsonl, optionally only calls that started by ``t_end``."""
    rows = []
    if Path(calls_path).exists():
        for line in Path(calls_path).read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    if t_end is not None:
        rows = [r for r in rows if r["t0"] <= t_end + 1e-3]
    per_tool = {}
    for r in rows:
        per_tool[r["tool"]] = per_tool.get(r["tool"], 0) + 1
    pp = [r for r in rows if r["tool"] == "pick_place"]
    exe = [r for r in pp if (r.get("summary") or "").startswith("executed")]
    judges = [r for r in rows if r["tool"] in ("judge", "done")]
    rej = [r for r in judges if "accepted=False" in (r.get("summary") or "")]
    mcp = sorted(rows, key=lambda r: r["t0"])        # MCP and Python-client calls (one Bash run = one batch)
    batches, last_end = 0, None
    for r in mcp:
        if last_end is None or r["t0"] - last_end > BATCH_GAP_S:
            batches += 1
        last_end = r["t1"] if last_end is None else max(last_end, r["t1"])
    return dict(tool_calls=len(rows), per_tool=per_tool,
                by_source={s: sum(1 for r in rows if r.get("source") == s) for s in {r.get("source") for r in rows}},
                placement_attempts=len(pp), placements_executed=len(exe), plan_failures=len(pp) - len(exe),
                judge_calls=len(judges), judge_rejections=len(rej),
                episodes=len({r["episode"] for r in rows}) if rows else 0,
                tool_errors=sum(1 for r in rows if not r.get("ok")),
                model_calls_inferred_lower_bound=batches,
                robot_busy_s=round(sum(r["dur_s"] for r in rows), 1))
