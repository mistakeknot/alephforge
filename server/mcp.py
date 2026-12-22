"""MCP server for alephforge — exposes health, model listing, and generation to Claude Code.

Launched via: uv run python -m alephforge.mcp
Declared in .claude-plugin/plugin.json mcpServers.alephforge
"""

from __future__ import annotations

import json
import sys

import httpx

INTERFERE_URL = "http://localhost:8421"


def _request(method: str, path: str, body: dict | None = None) -> dict:
    """Make a request to the alephforge HTTP server."""
    try:
        if method == "GET":
            r = httpx.get(f"{INTERFERE_URL}{path}", timeout=5.0)
        else:
            r = httpx.post(f"{INTERFERE_URL}{path}", json=body, timeout=120.0)
        return r.json()
    except Exception as e:
        return {"error": str(e)}


def handle_request(req: dict) -> dict:
    """Handle a JSON-RPC request from Claude Code."""
    method = req.get("method", "")
    params = req.get("params", {})
    req_id = req.get("id")

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "alephforge", "version": "0.1.1"},
            },
        }

    if method == "tools/list":
        response = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "alephforge_health",
                        "description": "Check alephforge server health, thermal state, and loaded models",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                    {
                        "name": "alephforge_models",
                        "description": "List loaded models in the alephforge Metal subprocess",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                    {
                        "name": "alephforge_load",
                        "description": "Preload a model into the Metal subprocess",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "model": {
                                    "type": "string",
                                    "description": "HuggingFace model ID (e.g., mlx-community/Qwen3.5-35B-A3B-4bit)",
                                },
                            },
                            "required": ["model"],
                        },
                    },
                ],
            },
        }

        # Advertise aliases on one server. Do not start a second Metal worker.
        tools = response["result"]["tools"]
        tools.extend(dict(t, name=t["name"].replace("alephforge_", "interfer_", 1))
                     for t in tools.copy())
        return response

    if method == "tools/call":
        tool_name = params.get("name", "")
        if isinstance(tool_name, str) and tool_name.startswith("interfer_"):
            tool_name = "alephforge_" + tool_name.removeprefix("interfer_")
        tool_args = params.get("arguments", {})

        if tool_name == "alephforge_health":
            result = _request("GET", "/health")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
                },
            }

        if tool_name == "alephforge_models":
            result = _request("GET", "/health")
            models = result.get("models", [])
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps({"loaded_models": models}, indent=2),
                        }
                    ],
                },
            }

        if tool_name == "alephforge_load":
            model = tool_args.get("model", "")
            result = _request("POST", "/v1/models/load", {"model": model})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
        }

    if method == "notifications/initialized":
        return None  # No response for notifications

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Unknown method: {method}"},
    }


def main() -> None:
    """Run the MCP server on stdin/stdout (stdio transport)."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        except json.JSONDecodeError:
            sys.stderr.write(f"Invalid JSON: {line[:100]}\n")
        except Exception as e:
            sys.stderr.write(f"Error: {e}\n")


if __name__ == "__main__":
    main()
