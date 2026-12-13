"""Stdio MCP server the agent CLI starts; forwards every request to the robot service's Unix socket.

Standard library only (runs with ``python -I``; RAX's ``harness/mcp_bridge.py`` plays the same role). The
session runner copies this file into the session directory so the agent never needs to read the repository.

    python -I bridge.py <socket>
"""
import json
import socket
import sys

SOCK = sys.argv[1]
PROTOCOL = "2025-06-18"


def service(req):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(SOCK)
    try:
        s.sendall((json.dumps(req) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(1 << 20)
            if not chunk:
                break
            buf += chunk
        return json.loads(buf.decode())
    finally:
        s.close()


def reply(mid, result=None, error=None):
    msg = {"jsonrpc": "2.0", "id": mid}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        method, mid = msg.get("method"), msg.get("id")
        if mid is None:                       # notification (initialized, cancelled, ...)
            continue
        try:
            if method == "initialize":
                ver = (msg.get("params") or {}).get("protocolVersion") or PROTOCOL
                reply(mid, {"protocolVersion": ver, "capabilities": {"tools": {"listChanged": False}},
                            "serverInfo": {"name": "robot", "version": "1.0"}})
            elif method == "ping":
                reply(mid, {})
            elif method == "tools/list":
                rep = service({"op": "list_tools"})
                reply(mid, {"tools": rep.get("result") or []})
            elif method == "tools/call":
                p = msg.get("params") or {}
                rep = service({"op": "call", "name": p.get("name"), "arguments": p.get("arguments") or {},
                               "source": "mcp"})
                res = rep.get("result")
                text = json.dumps(res if res is not None else {"error": rep.get("error")})
                reply(mid, {"content": [{"type": "text", "text": text}], "isError": not rep.get("ok", False)})
            elif method in ("resources/list", "prompts/list"):
                reply(mid, {method.split("/")[0]: []})
            else:
                reply(mid, error={"code": -32601, "message": f"method not found: {method}"})
        except Exception as e:  # noqa: BLE001
            reply(mid, error={"code": -32000, "message": f"robot service unreachable: {type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
