import pytest

from healthrag.extraction import Triple
from healthrag.graph import PropertyGraph
from healthrag.index import VectorIndex, cosine, embed
from healthrag.cache import SemanticCache


def chain():
    g = PropertyGraph()
    for h, t in [("a", "b"), ("b", "c"), ("c", "d")]:
        g.add_triple(Triple(h, "INTERACTS_WITH", t, "d#0"))
    return g


def test_hop_radius_limits_traversal():
    g = chain()
    assert g.traverse(["a"], 1).nodes == {"a", "b"}
    assert g.traverse(["a"], 2).nodes == {"a", "b", "c"}
    assert g.traverse(["a"], 3).nodes == {"a", "b", "c", "d"}


def test_traversal_follows_edges_backwards():
    assert "a" in chain().traverse(["b"], 1).nodes


def test_repeated_fact_raises_weight_and_keeps_all_provenance():
    g = PropertyGraph()
    g.add_triple(Triple("a", "R", "b", "d#0"))
    g.add_triple(Triple("a", "R", "b", "d#1"))
    (edge,) = g.edges.values()
    assert edge.weight == 2 and edge.provenance == ["d#0", "d#1"]


def test_top_k_pruning_keeps_heaviest_edges():
    g = PropertyGraph()
    for i in range(5):
        g.add_triple(Triple("hub", "R", f"n{i}", "d#0"))
    for _ in range(3):
        g.add_triple(Triple("hub", "R", "n4", "d#1"))
    sub = g.traverse(["hub"], 1, top_k_edges=2)
    assert len(sub.edges) == 2
    assert "n4" in sub.nodes  # the weight-4 edge survives


def test_unknown_seed_gives_empty_subgraph():
    assert chain().traverse(["zzz"], 2).edges == []


def test_embedding_is_deterministic_and_normalised():
    assert embed("renal dosing") == embed("renal dosing")
    assert abs(cosine(embed("renal dosing"), embed("renal dosing")) - 1.0) < 1e-9


def test_vector_search_ranks_closest_first():
    idx = VectorIndex()
    idx.add("renal", "dosage adjustment in renal impairment")
    idx.add("billing", "prior authorization billing codes")
    assert idx.search("renal impairment dosage", 2)[0][0] == "renal"


def test_cache_hit_on_identical_miss_on_different_entity():
    c = SemanticCache(0.94)
    c.put("Which drugs interact with Zorvex?", "zorvex-result")
    assert c.get("Which drugs interact with Zorvex?") == "zorvex-result"
    assert c.get("Which drugs interact with Lumarin?") is None  # near-identical wording, different drug
    assert (c.hits, c.misses) == (1, 1)


def test_cache_is_bounded_and_evicts_least_recently_used():
    c = SemanticCache(0.94, max_entries=3)
    for q in ("alpha one", "beta two", "gamma three"):
        c.put(q, q)
    assert c.get("alpha one") == "alpha one"  # touch: alpha is now the most recent
    c.put("delta four", "delta four")  # evicts beta, the least recently used
    assert len(c) == 3
    assert c.get("beta two") is None and c.get("alpha one") == "alpha one"


def test_cache_survives_concurrent_use():
    import threading
    c = SemanticCache(0.94, max_entries=50)
    errors = []

    def worker(n):
        try:
            for i in range(200):
                c.put(f"query {n} {i}", i)
                c.get(f"query {n} {i - 1}")
        except Exception as exc:  # e.g. "dictionary changed size during iteration"
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert errors == [] and len(c) <= 50


def test_sparse_cosine_matches_dense():
    from healthrag.index import cosine_sparse, sparse
    a, b = embed("which drugs interact with zorvex"), embed("which drugs interact with lumarin")
    assert cosine_sparse(sparse(a), sparse(b)) == pytest.approx(cosine(a, b))
