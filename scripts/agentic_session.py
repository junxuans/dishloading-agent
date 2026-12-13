"""One agentic evaluation session (dish_arrange/arrangement/agentic/EVAL.md).

    python scripts/agentic_session.py --arm assisted --seed 0 --agent agy --cap 60

Session = one scene (seed), one arm (raw or assisted), one isolated workspace and CLI home.
The runner starts the robot service (the sole process owning MuJoCo), launches the agent CLI
headless, tracks model calls live, stops immediately at the first 5/5 judge acceptance or cap,
and writes ``out/agentic/<arm>_s<S>_r<R>[_<agent>].json``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dish_arrange.arrangement.agentic import accounting as acc  # noqa: E402
from dish_arrange.arrangement.agentic.workspace import agy_home, claude_home, codex_home, write_workspace  # noqa: E402

DEFAULT_ROOT = Path(os.environ.get("DISH_AGENTIC_ROOT", str(Path("/tmp") / "dish-arrange-agentic")))
START_PROMPT = ("Read AGENTS.md and TASK.md, then complete the task in TASK.md using the robot tools. "
                "Stop as soon as the judge accepts the scene.")
RESUME_PROMPT = ("The judge has not accepted the scene yet and your budget is not used up. Continue the task from "
                 "the live state (call observe), and stop as soon as the judge accepts the scene.")
BIN = Path.home() / ".local" / "bin"
AGY_BIN = Path(shutil.which("agy") or (BIN / "agy"))


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def ping(sock: str) -> bool:
    import socket as so
    try:
        s = so.socket(so.AF_UNIX, so.SOCK_STREAM)
        s.settimeout(5)
        s.connect(sock)
        s.sendall(b'{"op": "ping"}\n')
        ok = b"pong" in s.recv(1024)
        s.close()
        return ok
    except OSError:
        return False


def request(sock: str, req: dict, timeout=None) -> dict:
    import socket as so
    s = so.socket(so.AF_UNIX, so.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(sock)
    s.sendall((json.dumps(req) + "\n").encode())
    buf = b""
    while not buf.endswith(b"\n"):
        c = s.recv(1 << 20)
        if not c:
            break
        buf += c
    s.close()
    return json.loads(buf.decode())


def stop_group(proc, grace=15):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(5)


def agent_env(args, home: Path, ws: Path, python: str) -> dict:
    path_parts = [str(Path(python).parent), str(AGY_BIN.parent), str(BIN), "/usr/bin", "/bin"]
    env = {"PATH": ":".join(path_parts), "LANG": "C.UTF-8", "TERM": "dumb",
           "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "USER": os.environ.get("USER", "")}
    # no TMPDIR override: Claude Code's sandbox puts its socat bridge sockets there (a long path fails)
    if args.agent == "claude":
        env.update(HOME=str(home), CLAUDE_CONFIG_DIR=str(home), DISABLE_AUTOUPDATER="1",
                   MCP_TOOL_TIMEOUT=str(3600 * 1000), BASH_MAX_TIMEOUT_MS=str(20 * 60 * 1000),
                   CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
        if os.environ.get("ANTHROPIC_API_KEY"):
            env["ANTHROPIC_API_KEY"] = os.environ["ANTHROPIC_API_KEY"]
    elif args.agent == "agy":
        env.update(HOME=str(home))
        for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            if os.environ.get(k):
                env[k] = os.environ[k]
    else:
        env.update(HOME=str(home), CODEX_HOME=str(home))
        for k in ("OPENAI_API_KEY",):
            if os.environ.get(k):
                env[k] = os.environ[k]
    return env


def agent_cmd(args, home: Path, ws: Path, sock_dir: Path, prompt: str, resume: str = None) -> list:
    if args.agent == "claude":
        cmd = [str(BIN / "claude"), "-p", "--model", args.model, "--mcp-config", str(home / "mcp.json"),
               "--strict-mcp-config", "--output-format", "stream-json", "--verbose",
               "--disallowedTools", "WebFetch", "WebSearch", "Agent", "Task"]
        if args.mcp_only:
            # every robot call is then one MCP tool use inside a model turn (no Python client batching dozens of
            # calls into one Bash command); memory notes still go through Read/Write/Edit
            cmd += ["Bash"]
        if args.effort:
            cmd += ["--effort", args.effort]
        if resume:
            cmd += ["--resume", resume]
        return cmd + ["--", prompt]
    if args.agent == "agy":
        cmd = [str(AGY_BIN), "--model", args.model, "--output-format", "stream-json",
               "--disable-slash-commands", "--dangerously-skip-permissions"]
        if args.effort:
            cmd += ["--effort", args.effort]
        if not args.no_sandbox:
            cmd += ["--sandbox", "--add-dir", str(sock_dir)]
        if resume:
            cmd += ["--resume", resume]
        return cmd + ["-p", prompt]
    cmd = [str(BIN / "codex"), "--cd", str(ws), "exec"]
    if resume:
        cmd += ["resume", resume]
    cmd += ["--skip-git-repo-check", "--json"]
    if args.model:
        cmd += ["-m", args.model]
    return cmd + [prompt]


def session_id_of(args, stdout: Path) -> str:
    """The CLI's conversation id (for --resume) from its JSON stdout."""
    if not stdout.exists():
        return None
    for line in stdout.read_text(errors="replace").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if args.agent == "claude" and r.get("session_id"):
            return r["session_id"]
        if args.agent == "agy":
            cid = r.get("conversation_id") or (r.get("result") or {}).get("conversation_id")
            if cid:
                return cid
        if args.agent == "codex" and r.get("type") == "thread.started" and r.get("thread_id"):
            return r["thread_id"]
    return None


def cli_results(stdouts, agent: str = "claude") -> dict:
    """CLI stream-json ``result`` events: cost / turn counts per run (absent if killed)."""
    out = dict(runs=0, total_cost_usd=0.0, num_turns=0, results=[])
    for p in stdouts:
        if not Path(p).exists():
            continue
        for line in Path(p).read_text(errors="replace").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if agent == "claude" and r.get("type") == "result":
                out["runs"] += 1
                # a resumed run reports the conversation's cumulative cost: keep the max, do not sum
                out["total_cost_usd"] = max(out["total_cost_usd"], float(r.get("total_cost_usd") or 0.0))
                out["num_turns"] += int(r.get("num_turns") or 0)
                out["results"].append({k: r.get(k) for k in ("subtype", "is_error", "num_turns", "total_cost_usd",
                                                             "duration_ms", "terminal_reason", "session_id")})
            elif agent == "agy" and r.get("event") == "result":
                res = r.get("result") or {}
                out["runs"] += 1
                out["num_turns"] += int(res.get("num_turns") or 0)
                out["results"].append({k: res.get(k) for k in ("conversation_id", "status", "duration_seconds",
                                                               "num_turns", "usage")})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", required=True, choices=["raw", "assisted", "naive", "analytic"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--agent", choices=["claude", "codex", "agy"], default="agy")
    ap.add_argument("--cap", type=int, default=60, help="model API calls (assistant turns) before the session is censored")
    ap.add_argument("--model", default=None,
                    help="frozen model (default claude-opus-5-5 for claude, gemini-4-neon-high for agy; codex: config default)")
    ap.add_argument("--effort", default="high", help="reasoning effort, fixed for every session")
    ap.add_argument("--wall-hours", type=float, default=8.0)
    ap.add_argument("--max-resumes", type=int, default=5, help="relaunch the agent if it ends its turn before success/cap")
    ap.add_argument("--reach-mode", choices=["ik", "mlp"], default="ik",
                    help="assisted arm reachability checker backend: exact collision-aware IK (default) or MLP")
    ap.add_argument("--mcp-only", action="store_true",
                    help="claude only: also disallow Bash, so the robot is driven only through the MCP tools")
    ap.add_argument("--mugs", type=int, default=2)
    ap.add_argument("--bowls", type=int, default=2)
    ap.add_argument("--plates", type=int, default=1)
    ap.add_argument("--varied-shapes", action="store_true",
                    help="use seed-indexed held-out mug IDs and varied bowl/plate dimensions")
    ap.add_argument("--no-sandbox", action="store_true", help="claude/agy: disable sandbox for the agent's commands")
    ap.add_argument("--no-planner-fix", action="store_true",
                    help="disable DISH_PLANNER_FIX=1 in the robot service (reproduce pre-fix pick_place)")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="session directories (outside the repo)")
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "agentic")
    ap.add_argument("--python", default=sys.executable, help="python for the service, the MCP bridge and the agent")
    args = ap.parse_args()
    if args.model is None:
        if args.agent == "claude":
            args.model = "claude-opus-5-5"
        elif args.agent == "agy":
            args.model = "gemini-4-neon-high"
    name = f"{args.arm}_s{args.seed}_r{args.repeat}" + ("" if args.agent == "claude" else f"_{args.agent}")
    sess = args.root / f"{name}_{datetime.now().strftime('%m%d%H%M%S')}"
    sock_dir = sess / "s"
    sock = str(sock_dir / "sock")
    assert len(sock) < 104, f"socket path too long ({len(sock)}): {sock}"
    ws, home, svc_dir = sess / "workspace", sess / "home", sess / "service"
    sock_dir.mkdir(parents=True)
    bridge = sess / "bridge.py"
    shutil.copy(ROOT / "dish_arrange/arrangement/agentic/bridge.py", bridge)
    log(f"session {name} in {sess}")

    # ---------------------------------------------------------------- robot service
    svc_cmd = [args.python, "-u", "-m", "dish_arrange.arrangement.agentic.server", "--arm", args.arm,
               "--seed", str(args.seed), "--socket", sock, "--out", str(svc_dir), "--mugs", str(args.mugs),
               "--bowls", str(args.bowls), "--plates", str(args.plates), "--reach-mode", args.reach_mode] \
              + (["--varied-shapes"] if args.varied_shapes else [])
    svc_env = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"),
                   DISH_PLANNER_FIX="0" if args.no_planner_fix else os.environ.get("DISH_PLANNER_FIX", "1"))
    svc_log = open(sess / "service.log", "w")
    t_start = time.time()
    svc = subprocess.Popen(svc_cmd, cwd=str(ROOT), env=svc_env, stdout=svc_log, stderr=subprocess.STDOUT,
                           start_new_session=True)
    while not (svc_dir / "ready.json").exists():
        if svc.poll() is not None:
            raise SystemExit(f"robot service died during setup; see {sess / 'service.log'}")
        if time.time() - t_start > 1800:
            stop_group(svc)
            raise SystemExit("robot service setup > 30 min")
        time.sleep(1)
    ready = json.loads((svc_dir / "ready.json").read_text())
    assert ping(sock), "service not answering"
    setup_s = time.time() - t_start
    log(f"service ready in {setup_s:.0f}s; tools: {', '.join(ready['meta']['tools'])}")

    # ---------------------------------------------------------------- workspace + home
    write_workspace(ws, args.arm, ready["meta"]["objects"], 4, args.cap, sock, agent=args.agent)
    if args.agent == "claude":
        claude_home(home, ws, sock_dir, bridge, sock, args.python, sandbox=not args.no_sandbox)
    elif args.agent == "agy":
        agy_home(home, ws, sock_dir, bridge, sock, args.python)
    else:
        codex_home(home, ws, bridge, sock, args.python, model=args.model, effort=args.effort)
    env = agent_env(args, home, ws, args.python)

    stdouts, launches, stop_reason, resume_id = [], [], None, None
    agy_seen_t = {}

    def calls_now():
        if args.agent == "claude":
            return acc.claude_calls(home)
        if args.agent == "agy":
            c = acc.agy_calls(stdouts, agy_seen_t)
            now = time.time()
            for key in c:
                if key not in agy_seen_t:
                    agy_seen_t[key] = now
                    c[key]["t"] = now
            return c
        return acc.codex_calls(home)

    def svc_state():
        try:
            return json.loads((svc_dir / "state.json").read_text())
        except (OSError, ValueError):
            return {}

    # ---------------------------------------------------------------- agent loop
    t_agent0 = time.time()
    prompt = START_PROMPT
    proc = None
    try:
        for k in range(args.max_resumes + 1):
            out_path = sess / f"agent_stdout_{k}.jsonl"
            stdouts.append(out_path)
            cmd = agent_cmd(args, home, ws, sock_dir, prompt, resume=resume_id)
            launches.append(dict(k=k, t=time.time(), cmd=cmd[:-1] + ["<prompt>"], prompt=prompt))
            log(f"launch {k}: {' '.join(cmd[:8])} ...")
            with open(out_path, "w") as fo, open(sess / f"agent_stderr_{k}.log", "w") as fe:
                proc = subprocess.Popen(cmd, cwd=str(ws), env=env, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL,
                                        start_new_session=True)
                last_n = -1
                while True:
                    time.sleep(2)
                    st = svc_state()
                    n = len(calls_now())
                    if n != last_n:
                        log(f"model calls {n}, robot tool calls {st.get('n_calls')}, success {st.get('success')}")
                        last_n = n
                    if st.get("success"):
                        stop_reason = "success"
                        break
                    if n > args.cap:
                        stop_reason = "cap"
                        break
                    if time.time() - t_agent0 > args.wall_hours * 3600:
                        stop_reason = "wall"
                        break
                    if proc.poll() is not None:
                        break
                stop_group(proc)
            launches[-1].update(end=time.time(), returncode=proc.returncode)
            if stop_reason:
                break
            resume_id = session_id_of(args, out_path) or resume_id
            if resume_id is None:
                stop_reason = "agent_exit_no_session"
                break
            prompt = RESUME_PROMPT
        else:
            stop_reason = "agent_exit"
    finally:
        stop_group(proc)
        t_agent1 = time.time()
        time.sleep(1)
        st = svc_state()
        try:
            request(sock, {"op": "shutdown"}, timeout=10)
        except OSError:
            pass
        try:
            svc.wait(30)
        except subprocess.TimeoutExpired:
            stop_group(svc)

    # ---------------------------------------------------------------- accounting
    calls = calls_now()
    fa = st.get("first_accept")
    t_acc = fa["t"] if fa else None
    n_to_success = acc.count_until(calls, t_acc) if fa else None
    success = bool(fa) and n_to_success <= args.cap
    svc_all = acc.service_counts(svc_dir / "calls.jsonl")
    svc_succ = acc.service_counts(svc_dir / "calls.jsonl", t_acc) if fa else None
    models = sorted({c.get("model") for c in calls.values() if c.get("model")})
    row = dict(
        name=name, arm=args.arm, varied_shapes=args.varied_shapes, seed=args.seed,
        repeat=args.repeat, agent=args.agent,
        model=args.model, models_seen=models, effort=args.effort, cap=args.cap, session_dir=str(sess),
        success=success, censored=not success, stop_reason=stop_reason,
        model_calls_to_success=n_to_success if success else None,
        model_calls_total=len(calls),
        robot_tool_calls_to_success=svc_succ["tool_calls"] if success else None,
        placement_attempts_to_success=svc_succ["placement_attempts"] if success else None,
        judge_rejections_to_success=svc_succ["judge_rejections"] if success else None,
        service=svc_all, service_to_success=svc_succ,
        tokens=acc.token_totals(calls), tokens_to_success=acc.token_totals(calls, t_acc) if fa else None,
        cli=cli_results(stdouts, args.agent) if args.agent in ("claude", "agy") else None,
        first_accept=fa, episodes=st.get("episodes"), final_n_calls=st.get("n_calls"),
        timing=dict(service_setup_s=round(setup_s, 1), agent_wall_s=round(t_agent1 - t_agent0, 1),
                    to_success_s=round(t_acc - t_agent0, 1) if fa else None),
        launches=launches, service_meta=ready["meta"],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{name}.json"
    out.write_text(json.dumps(row, indent=1, default=float))
    log(f"{name}: success={success} stop={stop_reason} model calls {len(calls)} (to success {n_to_success}), "
        f"robot calls {svc_all['tool_calls']}, pick_place {svc_all['placement_attempts']}, "
        f"rejections {svc_all['judge_rejections']}, est cost ${row['tokens']['est_cost_usd']} -> {out}")


if __name__ == "__main__":
    main()
