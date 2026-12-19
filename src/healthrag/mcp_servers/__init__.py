"""Three MCP servers. Each module has build_server(...) and a stdio entry point:

    python -m healthrag.mcp_servers.clinical_terminology
    python -m healthrag.mcp_servers.graph_store
    python -m healthrag.mcp_servers.telemetry_store
"""

from pathlib import Path

from ..datagen import load_documents
from ..pipeline import GraphRAG
from ..storage import get_store


def load_rag(data_dir: str | Path = "data") -> GraphRAG:
    """Load the saved graph, or build it from the synthetic documents if none is saved."""
    try:
        return GraphRAG.load(get_store())
    except Exception:
        rag = GraphRAG()
        rag.build(load_documents(data_dir))
        return rag
