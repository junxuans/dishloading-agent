"""Robot service process: one ``RobotService`` on a Unix socket (newline-delimited JSON, one request per line).

    python -m dish_arrange.arrangement.agentic.server --arm naive --seed 0 --socket <dir>/sock --out <dir>/service

Requests: {"op": "ping"} | {"op": "list_tools"} | {"op": "call", "name": ..., "arguments": {...}, "source": "mcp"}
| {"op": "shutdown"}. Replies: {"ok": true, "result": ...} or {"ok": false, "error": ...}. Calls are serialised
by one lock (one simulator, one robot). The process writes ``<out>/ready.json`` when it accepts requests.
"""
from __future__ import annotations

import argparse
import json
import os
import socketserver
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOCK = threading.Lock()
SERVICE = None
STOP = threading.Event()


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                op = req.get("op")
                if op == "ping":
                    rep = dict(ok=True, result="pong")
                elif op == "list_tools":
                    rep = dict(ok=True, result=SERVICE.tool_list())
                elif op == "call":
                    with LOCK:
                        res = SERVICE.call(req["name"], req.get("arguments") or {}, req.get("source", "mcp"))
                    rep = dict(ok="error" not in res, result=res)
                elif op == "state":
                    rep = dict(ok=True, result=json.loads(SERVICE.state_path.read_text()))
                elif op == "shutdown":
                    rep = dict(ok=True, result="bye")
                    STOP.set()
                else:
                    rep = dict(ok=False, error=f"unknown op {op!r}")
            except Exception as e:  # noqa: BLE001
                rep = dict(ok=False, error=f"{type(e).__name__}: {e}")
            self.wfile.write((json.dumps(rep, default=float) + "\n").encode())
            self.wfile.flush()


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def main():
    global SERVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["raw", "assisted", "naive", "analytic"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--mugs", type=int, default=2)
    ap.add_argument("--bowls", type=int, default=2)
    ap.add_argument("--plates", type=int, default=1)
    ap.add_argument("--reach-mode", choices=["ik", "mlp"], default="ik")
    ap.add_argument("--prescreen", action="store_true",
                    help="pick_place through task_plan.plan_task (planning-world settle check before executing)")
    ap.add_argument("--no-lndf", action="store_true")
    ap.add_argument("--varied-shapes", action="store_true",
                    help="use seed-indexed held-out mug IDs and varied bowl/plate dimensions")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    from dish_arrange.arrangement.agentic.service import RobotService
    t0 = time.time()
    SERVICE = RobotService(args.arm, args.seed, args.out, n_mugs=args.mugs, n_bowls=args.bowls, n_plates=args.plates,
                           reach_mode=args.reach_mode, use_lndf=not args.no_lndf,
                           prescreen=args.prescreen, varied_shapes=args.varied_shapes)
    print(f"[service] {args.arm} seed {args.seed}: ready in {time.time() - t0:.0f}s; grasps "
          + ", ".join(f"{o}:{len(g)}" for o, g in SERVICE.hyps.items()), flush=True)
    sock = Path(args.socket)
    if sock.exists():
        sock.unlink()
    srv = Server(str(sock), Handler)
    os.chmod(sock, 0o600)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    (args.out / "ready.json").write_text(json.dumps(dict(pid=os.getpid(), t=time.time(), socket=str(sock),
                                                         meta=SERVICE.meta), default=float))
    STOP.wait()
    time.sleep(0.2)
    srv.shutdown()
    sock.unlink(missing_ok=True)
    print("[service] stopped", flush=True)


if __name__ == "__main__":
    main()
