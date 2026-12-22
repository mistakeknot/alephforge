import json
from pathlib import Path
import subprocess
import sys
import tomllib

from server import mcp
from server.experiments.config import load_experiment_configs

ROOT = Path(__file__).resolve().parents[1]


def test_renamed_package_and_manifests():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["name"] == "alephforge"
    assert project["scripts"]["alephforge"] == project["scripts"]["interfer"]
    for name in (".claude-plugin/plugin.json", "kimi.plugin.json", ".claude-plugin/integration.json"):
        manifest = json.loads((ROOT / name).read_text())
        assert manifest["name"] == "alephforge"
        if "mcpServers" in manifest:
            assert list(manifest["mcpServers"]) == ["alephforge"]
    for mod in ("server", "alephforge"):
        result = subprocess.run([sys.executable, "-m", mod, "--help"], capture_output=True, text=True)
        assert result.returncode == 0 and "usage: alephforge" in result.stdout


def test_mcp_aliases(monkeypatch):
    def call(method, **params):
        return mcp.handle_request(dict(method=method, params=params, id=1))["result"]
    assert call("initialize")["serverInfo"]["name"] == "alephforge"
    listed = {t["name"] for t in call("tools/list")["tools"]}
    seen = []
    def fake(*args):
        seen.append(args)
        return {"models": ["one"]}
    monkeypatch.setattr(mcp, "_request", fake)
    for suffix in ("health", "models", "load"):
        names = ["alephforge_" + suffix, "interfer_" + suffix]
        assert set(names) <= listed
        outputs = [call("tools/call", name=n, arguments={"model": "one"}) for n in names]
        assert outputs[0] == outputs[1] and seen[-1] == seen[-2]
    assert len(seen) == 6


def test_new_env_overrides_old(monkeypatch):
    monkeypatch.setenv("ALEPHFORGE_EXP_EARLYEXIT_ENABLED", "true")
    monkeypatch.setenv("INTERFERE_EXP_EARLYEXIT_ENABLED", "false")
    assert load_experiment_configs()["earlyexit"].enabled


def test_legacy_plugin_overlay_and_stdio():
    for name in (".claude-plugin/plugin.json", "kimi.plugin.json", ".claude-plugin/integration.json"):
        manifest = json.loads((ROOT / "compat/interfer" / name).read_text())
        assert manifest["name"] == "interfer"
        if "mcpServers" in manifest:
            assert list(manifest["mcpServers"]) == ["interfer"]
            assert manifest["mcpServers"]["interfer"]["args"][-1] == "server.mcp"
    for mod in ("server.mcp", "alephforge.mcp"):
        rpc = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        result = subprocess.run([sys.executable, "-m", mod], input=rpc + "\n",
                                capture_output=True, text=True, timeout=10, check=True)
        names = {t["name"] for t in json.loads(result.stdout)["result"]["tools"]}
        assert {"interfer_health", "alephforge_health"} <= names
