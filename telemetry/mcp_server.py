"""Official MCP SDK v1 server: stdio or mounted Streamable HTTP."""

import os

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from telemetry.tools import create_chart, detect_anomalies, list_cycles, query_data


def build_mcp() -> FastMCP:
    hosts = ["localhost", "localhost:*", "127.0.0.1", "127.0.0.1:*", "[::1]", "[::1]:*"]
    public_hosts = [
        item.strip() for item in os.getenv("MCP_ALLOWED_HOSTS", "").split(",") if item.strip()
    ]
    for env_name in ("RENDER_EXTERNAL_HOSTNAME", "SPACE_HOST"):
        host = os.getenv(env_name)
        if host:
            public_hosts.append(host.removeprefix("https://").removeprefix("http://").split("/")[0])
    hosts.extend(public_hosts)
    origins = ["http://localhost:*", "http://127.0.0.1:*"]
    origins.extend(f"https://{host}" for host in public_hosts)
    server = FastMCP(
        "Telemetry Anomaly Agent",
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=hosts,
            allowed_origins=origins,
        ),
    )
    for function in (list_cycles, query_data, detect_anomalies, create_chart):
        server.tool()(function)
    return server


if __name__ == "__main__":
    build_mcp().run(transport="stdio")
