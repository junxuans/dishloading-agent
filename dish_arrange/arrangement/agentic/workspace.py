"""Fresh isolated agent workspace and CLI home for one benchmark session."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import List

from .service import tools_for

TEMPLATES = Path(__file__).resolve().parent / "templates"
REPO = Path(__file__).resolve().parents[3]
HIDDEN = [REPO.parent,                                   # hide source repository and sibling directories
          Path.home() / ".claude", Path.home() / ".claude.json", Path.home() / ".codex", Path.home() / ".gemini",
          Path.home() / ".ssh", Path.home() / ".config", Path.home() / ".netrc", Path.home() / ".git-credentials"]

EXTRA_TOOLS = {
    "within": "- `within(object, pose)`: is the dish inside its rack cell at that pose?",
    "cfree": "- `cfree(object_a, pose_a, object_b, pose_b)`: are two dishes at those poses clear of each other?",
    "hand_clearance": "- `hand_clearance(object, grasp, pose)`: is the released hand clear of the rack and the other dishes?",
    "reach": "- `reach(object, grasp, pose)`: can the arm reach the release pose with that grasp?",
    "orientation": ("- `orientation(object, pose, grasp?)`: is the planned tilt in the acceptance band, what tilt will the "
                    "dish settle to after release, will it fall, would the released hand point up?"),
}


def extra_tools_text(arm: str) -> str:
    names = [n for n in tools_for(arm) if n in EXTRA_TOOLS]
    if not names:
        return ""
    lines = ["", "Checkers (queries only, nothing moves). Every checker returns a logit: sigmoid(logit) = probability "
             "that the constraint is violated; negative = satisfied. `pose` takes the same forms as `pick_place`'s "
             "`target`, plus `{current: true}`:", ""]
    lines += [EXTRA_TOOLS[n] for n in names]
    return "\n".join(lines) + "\n"


def write_workspace(ws: Path, arm: str, objects: List[str], n_cells: int, cap: int, socket: str,
                    agent: str = "claude") -> None:
    ws.mkdir(parents=True, exist_ok=False)
    for d in ("memory", "skills", "code/dish_rack"):
        (ws / d).mkdir(parents=True, exist_ok=True)
    task = (TEMPLATES / "TASK.md").read_text().format(
        n_objects=len(objects), object_list=", ".join(objects), n_cells=n_cells, last_cell=n_cells - 1, cap=cap,
        extra_tools=extra_tools_text(arm))
    (ws / "TASK.md").write_text(task)
    shutil.copy(TEMPLATES / "AGENTS.md", ws / "AGENTS.md")
    if agent == "claude":
        shutil.copy(TEMPLATES / "CLAUDE.md", ws / "CLAUDE.md")
    shutil.copy(TEMPLATES / "PROGRESS.md", ws / "memory" / "PROGRESS.md")
    shutil.copy(TEMPLATES / "controller.py", ws / "code" / "dish_rack" / "controller.py")
    (ws / "code" / "robot.py").write_text((TEMPLATES / "robot.py").read_text().replace("{socket}", socket))


def claude_home(home: Path, ws: Path, sock_dir: Path, bridge: Path, socket: str, python: str,
                sandbox: bool = True, tool_timeout_s: int = 3600) -> Path:
    """CLAUDE_CONFIG_DIR for the session: settings (permissions + sandbox), MCP config, onboarding/trust state."""
    home.mkdir(parents=True, exist_ok=True)
    rule = lambda tool, p: f"{tool}(/{p})"            # noqa: E731  (absolute paths are written //like/this)
    hidden = [str(p) for p in HIDDEN] + [str(ws.parent.parent)]       # other sessions too; ws is re-allowed
    deny = ["WebFetch", "WebSearch", "Agent", "Task"]
    for p in hidden:
        deny += [rule("Read", f"{p}/**"), rule("Read", p)]
    settings = {
        "permissions": {"defaultMode": "acceptEdits",
                        "allow": ["mcp__robot", "Bash", rule("Read", f"{ws}/**"), rule("Edit", f"{ws}/**"),
                                  rule("Write", f"{ws}/**"), "Glob", "Grep"],
                        "deny": deny},
        "cleanupPeriodDays": 3650,
        "autoMemoryEnabled": False,
    }
    if sandbox:
        settings["sandbox"] = {
            "enabled": True, "failIfUnavailable": True, "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
            "filesystem": {"allowWrite": [str(ws), str(sock_dir)], "denyRead": hidden,
                           "allowRead": [str(ws), str(sock_dir)]},
            "network": {"allowedDomains": [], "allowAllUnixSockets": True, "allowLocalBinding": False}}
    (home / "settings.json").write_text(json.dumps(settings, indent=2))
    mcp = {"mcpServers": {"robot": {"type": "stdio", "command": python, "args": ["-I", str(bridge), socket]}}}
    (home / "mcp.json").write_text(json.dumps(mcp, indent=2))
    st = {"hasCompletedOnboarding": True,
          "projects": {str(ws): {"hasTrustDialogAccepted": True, "hasCompletedProjectOnboarding": True}}}
    (home / ".claude.json").write_text(json.dumps(st))
    if not os.environ.get("ANTHROPIC_API_KEY"):
        cred = Path.home() / ".claude" / ".credentials.json"
        if cred.exists():
            (home / ".credentials.json").symlink_to(cred)
    return home / "mcp.json"


def codex_home(home: Path, ws: Path, bridge: Path, socket: str, python: str, model: str = None,
               effort: str = None, tool_timeout_s: int = 3600) -> None:
    """CODEX_HOME for the session: config.toml (robot MCP server, workspace-write sandbox, no approvals, no web)
    and a link to the operator's ChatGPT login."""
    home.mkdir(parents=True, exist_ok=True)
    lines = []
    if model:
        lines.append(f'model = "{model}"')
    if effort:
        lines.append(f'model_reasoning_effort = "{effort}"')
    lines += ['approval_policy = "never"', 'sandbox_mode = "workspace-write"', 'web_search = "disabled"', "",
              "[sandbox_workspace_write]", "network_access = false", "",
              "[mcp_servers.robot]", f'command = "{python}"', f'args = ["-I", "{bridge}", "{socket}"]',
              f"tool_timeout_sec = {tool_timeout_s}", "startup_timeout_sec = 60", "",
              f'[projects."{ws}"]', 'trust_level = "trusted"']
    (home / "config.toml").write_text("\n".join(lines) + "\n")
    auth = Path.home() / ".codex" / "auth.json"
    if auth.exists():
        (home / "auth.json").symlink_to(auth)


def agy_home(home: Path, ws: Path, sock_dir: Path, bridge: Path, socket: str, python: str) -> Path:
    """Isolated HOME for an Antigravity CLI (``agy``) session: fresh ``.gemini/config/mcp_config.json``
    mounting only the ``robot`` stdio MCP server, fresh ``brain/`` and ``conversations/``, and symlinks
    to the operator's auth tokens and CLI binaries."""
    real_gem = Path.home() / ".gemini"
    gem = home / ".gemini"
    cfg = gem / "config"
    cli = gem / "antigravity-cli"
    cfg.mkdir(parents=True, exist_ok=True)
    cli.mkdir(parents=True, exist_ok=True)
    mcp = {"mcpServers": {"robot": {"command": python, "args": ["-I", str(bridge), socket]}}}
    mcp_path = cfg / "mcp_config.json"
    mcp_path.write_text(json.dumps(mcp, indent=2))
    (cfg / ".migrated").touch()
    # Link OAuth tokens and read-only CLI bundle from the user's ~/.gemini
    for rel in ("jetski-standalone-oauth-token",):
        src = real_gem / rel
        if src.exists() and not (gem / rel).exists():
            (gem / rel).symlink_to(src)
    for rel in ("antigravity-oauth-token", "bin", "builtin", "installation_id"):
        src = real_gem / "antigravity-cli" / rel
        if src.exists() and not (cli / rel).exists():
            (cli / rel).symlink_to(src)
    (cli / "settings.json").write_text(json.dumps({}, indent=2))
    return mcp_path
