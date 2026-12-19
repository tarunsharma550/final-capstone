"""MCP server: graph lookup and traversal over the property graph.

Backed by the in-process PropertyGraph. This is the slot where a Cosmos DB
(Gremlin) backend would plug in; no Cosmos connection exists in this project.
"""

from mcp.server.mcpserver import MCPServer

from ..pipeline import GraphRAG
from ..tools import subgraph_as_dicts


def build_server(rag: GraphRAG) -> MCPServer:
    server = MCPServer("graph-store")

    @server.tool()
    def find_entities(question: str) -> dict:
        """Return canonical entity ids mentioned in a question, as {"entities": [...]}."""
        return {"entities": rag.find_seeds(question)}

    @server.tool()
    def traverse_subgraph(seed_entities: list[str], max_hops: int = 2) -> dict:
        """Walk the graph from canonical entity ids, up to max_hops (1-3), pruned to top-k edges.
        Returns {"edges": [...]}."""
        return {"edges": subgraph_as_dicts(rag, seed_entities, max_hops)}

    @server.tool()
    def get_entity(entity_id: str) -> dict:
        """Label and incident edge ids for one entity."""
        if entity_id not in rag.graph.nodes:
            return {"found": False, "entity_id": entity_id}
        edges = sorted(e for e, x in rag.graph.edges.items() if entity_id in (x.source, x.target))
        return {"found": True, "entity_id": entity_id, "label": rag.label(entity_id), "edges": edges}

    return server


if __name__ == "__main__":
    from . import load_rag
    build_server(load_rag()).run()
