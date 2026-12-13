"""Python client for the robot tools (the same service the MCP tools talk to).

    from robot import call
    scene = call("observe")
    res = call("pick_place", object="mug_0", grasp="...", target={"cell": 0})
"""
import json
import socket

SOCKET = "{socket}"


def call(tool, **arguments):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(SOCKET)
    try:
        s.sendall((json.dumps({"op": "call", "name": tool, "arguments": arguments, "source": "python"}) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(1 << 20)
            if not chunk:
                break
            buf += chunk
    finally:
        s.close()
    rep = json.loads(buf.decode())
    return rep.get("result") if rep.get("result") is not None else {"error": rep.get("error")}


if __name__ == "__main__":
    import sys
    args = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    print(json.dumps(call(sys.argv[1], **args), indent=1))
