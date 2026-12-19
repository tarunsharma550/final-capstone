import pytest

from healthrag.tools import make_tools


@pytest.fixture(scope="module")
def tools(rag):
    return make_tools(rag)


def test_three_tools_exist_with_schemas(tools):
    assert set(tools) == {"phi_redaction_scrubber", "multi_hop_subgraph_retriever", "citation_verifier"}
    assert "seed_entities" in tools["multi_hop_subgraph_retriever"].args


def test_scrubber_tool(tools):
    assert "[SSN]" in tools["phi_redaction_scrubber"].invoke({"text": "ssn 123-45-6789"})


def test_retriever_tool_respects_hops(tools):
    one = tools["multi_hop_subgraph_retriever"].invoke({"seed_entities": ["zorvexamide"], "max_hops": 1})
    two = tools["multi_hop_subgraph_retriever"].invoke({"seed_entities": ["zorvexamide"], "max_hops": 2})
    assert {e["hop"] for e in one} == {1}
    assert 2 in {e["hop"] for e in two} and len(two) > len(one)
    assert all(e["docs"] for e in two)


def test_retriever_rejects_bad_hops(tools):
    with pytest.raises(Exception):
        tools["multi_hop_subgraph_retriever"].invoke({"seed_entities": ["zorvexamide"], "max_hops": 4})


@pytest.fixture(scope="module")
def ctx(tools):
    return tools["multi_hop_subgraph_retriever"].invoke({"seed_entities": ["zorvexamide"], "max_hops": 1})


GOOD = ("Zorvex (zorvexamide) INTERACTS_WITH Lumarin (lumarinol) "
        "[Source: drug_monographs | zorvexamide-INTERACTS_WITH->lumarinol]")


def verify(tools, claim, ctx):
    return tools["citation_verifier"].invoke({"claim": claim, "subgraph_context": ctx})


def test_verifier_accepts_supported_claim(tools, ctx):
    assert verify(tools, GOOD, ctx)["supported"]


@pytest.mark.parametrize("claim,reason", [
    ("Zorvex INTERACTS_WITH Lumarin", "no citation"),
    (GOOD.replace("zorvexamide-INTERACTS_WITH->lumarinol", "zorvexamide-INTERACTS_WITH->quennixate"), "not in context"),
    (GOOD.replace("drug_monographs", "reimbursement_policies"), "not a source"),
    (GOOD.replace("INTERACTS_WITH", "INHIBITS", 1), "does not state"),
    (GOOD.replace("Lumarin (lumarinol)", "Quennix"), "does not mention"),
])
def test_verifier_rejects_unsupported_claims(tools, ctx, claim, reason):
    r = verify(tools, claim, ctx)
    assert not r["supported"] and reason in r["reason"]
