# Alephforge

Local MLX-LM inference server for Apple Silicon, with priority queuing,
thermal-aware scheduling and experiment hooks.

## Requirements

- Apple Silicon Mac (inference runs on Metal)
- Python 3.12+ and [uv](https://docs.astral.sh/uv/)

## Run

```bash
uv run python -m alephforge --dry-run   # no model load; serves on port 8421
uv run python -m alephforge             # real MLX inference
curl http://localhost:8421/health
```

A Starlette process handles HTTP and talks to a separate Metal subprocess over
a multiprocessing queue. Server code is in `server/`, benchmarks in
`benchmarks/`, tests in `tests/`.

See `CLAUDE.md` and `AGENTS.md` for development notes.

## Migrating from Interfer

Use one server. The commands `alephforge`, `interfer`, `python -m alephforge`
and `python -m server` call the same implementation. The HTTP port, existing
metrics, storage paths and Python imports under `server` stay stable. The
new priority header is `X-Alephforge-Priority`. Both legacy spellings remain
accepted. Cascade responses carry both `X-Alephforge-Cascade` and
`X-Interfere-Cascade`. Experiment overrides under `ALEPHFORGE_EXP_` take
precedence over the old `INTERFERE_EXP_` names.

The canonical plugin uses `alephforge.mcp`. Both MCP entry points expose
`alephforge_{health,models,load}` and the corresponding `interfer_*` aliases.
Hosts that qualify tool IDs with a plugin or server name also need the old
namespace. For a legacy distribution, overlay `compat/interfer/` (including
the hidden `.claude-plugin/` directory) onto a separate copy of the source
before packaging. Install only one variant per host. A source rename does
not migrate a marketplace listing, host configuration or an installed package.
