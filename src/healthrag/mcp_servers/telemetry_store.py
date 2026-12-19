"""MCP server: record and query query-level metrics."""

from mcp.server.mcpserver import MCPServer

from ..telemetry import TelemetryStore


def build_server(store: TelemetryStore) -> MCPServer:
    server = MCPServer("telemetry-store")

    @server.tool()
    def record_metric(event: dict) -> dict:
        """Append one metric event (any JSON object) to the store."""
        return store.record(event)

    @server.tool()
    def query_metrics(limit: int = 20, cache_hit: bool | None = None) -> dict:
        """Most recent events as {"events": [...]}, optionally only cache hits or misses."""
        return {"events": store.query(limit, cache_hit)}

    @server.tool()
    def metrics_summary() -> dict:
        """Query count, refusals, cache hit ratio and token reduction so far."""
        return store.summary()

    return server


if __name__ == "__main__":
    import os
    build_server(TelemetryStore(os.environ.get("HEALTHRAG_TELEMETRY_FILE", "artifacts/telemetry.jsonl"))).run()
