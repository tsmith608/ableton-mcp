# Running from this folder with live reload

- `hot_server.py` is what the MCP client starts. It runs the server from this folder and restarts it when code changes.
- `install_dev.py "<User Library>"` puts a small loader in Ableton. It runs `AbletonMCP_Remote_Script/__init__.py` from this folder and reloads it when it changes.

Claude Desktop entry:

```json
"AbletonMCP": {
  "command": "uv",
  "args": ["run", "--directory", "C:\\AbletonMCP", "python", "dev/hot_server.py"],
  "env": {"ABLETON_MCP_DISABLE_TELEMETRY": "true"}
}
```

A broken edit is ignored and the previous version keeps running. Three things still need a restart: changes to `hot_server.py` (restart the client), changes to `live_loader.py` (reinstall it, then restart Live), and new dependencies (restart the client). Some clients also need a restart before they list newly added tools.
