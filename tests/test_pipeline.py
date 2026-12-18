import json
from pathlib import Path

from healthrag import GraphRAG, Settings
from healthrag.datagen import generate_documents, generate_questions, load_documents
from healthrag.evaluate import evaluate
from healthrag.storage import LocalStore

ROOT = Path(__file__).resolve().parent.parent


def test_committed_data_matches_generator():
    assert load_documents(ROOT / "data") == generate_documents()
    assert json.loads((ROOT / "data/questions.json").read_text()) == generate_questions()


def test_fake_data_has_one_and_two_hop_questions():
    assert {q["hops"] for q in generate_questions()} == {1, 2}


def test_graph_contents(rag):
    assert len(rag.chunks) == 14
    assert len(rag.graph.edges) == 13  # 16 extracted triples, 3 repeats merged
    zi = rag.graph.edges["zorvexamide-INTERACTS_WITH->lumarinol"]
    assert zi.weight == 2  # monograph + interaction matrix


def test_chunk_entity_pointers_are_bidirectional(rag):
    chunk = next(c for c in rag.chunks.values() if c.section == "Zorvex")
    assert "zorvexamide" in chunk.entity_ids
    for e in rag.graph.edges.values():
        for cid in e.provenance:
            assert e.source in rag.chunks[cid].entity_ids


def test_brand_name_and_generic_find_the_same_seed(rag):
    assert rag.find_seeds("Which drugs interact with Zorvex?") == ["zorvexamide"]
    assert rag.find_seeds("Which drugs interact with zorvexamide?") == ["zorvexamide"]


def test_icd_code_finds_condition(rag):
    assert rag.find_seeds("Which drugs are contraindicated with N18?") == ["icd10:n18"]


def test_context_recall_on_test_questions(rag):
    report = evaluate(rag, generate_questions())
    assert report["failures"] == []
    assert report["context_recall"] == 1.0


def test_default_two_hops_reaches_policy_but_one_hop_does_not(rag):
    q = "Does any drug that interacts with Zorvex require prior authorization, and under which rule?"
    assert "prior authorization rule pa-101" in rag.retrieve(q).subgraph.nodes
    fresh = GraphRAG(Settings(max_hops=1))
    fresh.build(generate_documents())
    assert "prior authorization rule pa-101" not in fresh.retrieve(q).subgraph.nodes


def test_answer_is_cited_and_unknown_questions_say_so(rag):
    text = rag.answer("Which drugs interact with Zorvex?")
    assert "[Source: drug_monographs | " in text
    assert rag.answer("What is the weather in Paris?") == "No supporting evidence found in the knowledge graph."


def test_repeat_question_hits_cache_but_other_drug_does_not():
    r = GraphRAG()
    r.build(generate_documents())
    assert not r.retrieve("Which drugs interact with Zorvex?").cache_hit
    assert r.retrieve("Which drugs interact with Zorvex?").cache_hit
    other = r.retrieve("Which drugs interact with Quennix?")
    assert not other.cache_hit and other.seeds == ["quennixate"]


def test_cache_is_per_hop_radius():
    r = GraphRAG()
    r.build(generate_documents())
    r.retrieve("Which drugs interact with Zorvex?", max_hops=1)
    assert not r.retrieve("Which drugs interact with Zorvex?", max_hops=2).cache_hit


def test_save_and_load_roundtrip(rag, tmp_path):
    rag.save(LocalStore(tmp_path))
    loaded = GraphRAG.load(LocalStore(tmp_path))
    assert loaded.graph.edges.keys() == rag.graph.edges.keys()
    q = "Which drugs interact with Zorvex?"
    assert loaded.answer(q) == rag.answer(q)
