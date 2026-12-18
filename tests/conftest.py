import pytest

from healthrag import GraphRAG
from healthrag.datagen import generate_documents


@pytest.fixture(scope="session")
def rag():
    r = GraphRAG()
    r.build(generate_documents())
    return r
