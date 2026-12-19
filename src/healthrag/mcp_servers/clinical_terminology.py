"""MCP server: look up ICD-10 codes and drug names in the project's synthetic vocabulary.

It covers only the invented drugs and the three ICD-10 codes in data/. It is not
connected to a real RxNorm or ICD-10 service.
"""

from mcp.server.mcpserver import MCPServer

from ..pipeline import GraphRAG


def build_server(rag: GraphRAG) -> MCPServer:
    server = MCPServer("clinical-terminology")
    lex, labels = rag.extraction.lexicon, rag.extraction.labels

    @server.tool()
    def lookup_icd10(code: str) -> dict:
        """Look up an ICD-10 code (e.g. N18). Returns the condition and its canonical id."""
        cid = lex.get(code.strip().lower())
        if not cid or not cid.startswith("icd10:"):
            return {"found": False, "code": code}
        return {"found": True, "code": code.upper(), "canonical_id": cid, "label": labels[cid]}

    @server.tool()
    def lookup_term(term: str) -> dict:
        """Resolve a brand name, generic name, condition name or code to its canonical id."""
        cid = lex.get(term.strip().lower())
        if not cid:
            return {"found": False, "term": term}
        return {"found": True, "term": term, "canonical_id": cid, "label": labels.get(cid, cid)}

    return server


if __name__ == "__main__":
    from . import load_rag
    build_server(load_rag()).run()
