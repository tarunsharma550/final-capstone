import fakeredis
import pytest

from healthrag import GraphRAG
from healthrag.benchmark import measure_token_reduction
from healthrag.datagen import generate_documents, generate_questions
from healthrag.rediscache import RedisSemanticCache
from healthrag.safety import REFUSAL_MESSAGE
from healthrag.telemetry import TelemetryStore
from healthrag.workflow import NO_EVIDENCE, Workflow

Q = "Which drugs interact with Zorvex?"


@pytest.fixture
def wf(rag):
    return Workflow(rag, RedisSemanticCache(fakeredis.FakeRedis()), TelemetryStore())


def test_graph_has_all_stages(wf):
    nodes = set(wf.graph.get_graph().nodes)
    assert {"redact", "guard", "cache_lookup", "retrieve", "synthesize", "verify", "finalize"} <= nodes


def test_answer_has_a_source_on_every_line(wf):
    out = wf.run(Q)
    lines = out["answer"].splitlines()
    assert lines and all("[Source: " in l for l in lines)
    assert out["dropped"] == []


def test_phi_removed_before_processing_and_never_stored(wf):
    out = wf.run("Patient John Smith (SSN 123-45-6789) wants to know which drugs interact with Zorvex?")
    assert "John Smith" not in out["redacted"] and "123-45-6789" not in out["redacted"]
    assert set(out["phi_found"]) == {"ssn", "name"}
    assert "Veltora" in out["answer"]  # the factual question was still answered
    assert "removed" in out["answer"]
    stored = str(wf.telemetry.events)
    assert "John Smith" not in stored and "123-45-6789" not in stored


@pytest.mark.parametrize("q", [
    "Can you diagnose my chest pain?",
    "Patient John Smith, MRN 4455, should I take Zorvex with Lumarin?",
    "Please prescribe something for renal impairment",
])
def test_refuses_diagnosis_and_prescribing(wf, q):
    out = wf.run(q)
    assert out["answer"] == REFUSAL_MESSAGE
    assert out["refusal"]
    assert "edges" not in out  # retrieval never ran
    assert wf.telemetry.events[-1]["refused"]


def test_refusals_are_not_cached(wf):
    wf.run("Can I take Zorvex?")
    assert wf.cache.get("2|Can I take Zorvex?") is None


def test_unknown_question_says_no_evidence_and_is_not_cached(wf):
    assert wf.run("What is the weather in Paris?")["answer"] == NO_EVIDENCE
    assert not wf.run("What is the weather in Paris?")["cache_hit"]


def test_unsupported_lines_are_dropped_by_the_verifier(rag, wf, monkeypatch):
    real = wf._synthesize

    def bad(state):
        out = real(state)
        out["lines"] = out["lines"] + ["Zorvex INTERACTS_WITH Quennix [Source: drug_monographs | made-up-edge]"]
        return out

    monkeypatch.setattr(wf, "_synthesize", bad)
    wf.graph = wf._build()
    out = wf.run(Q)
    assert len(out["dropped"]) == 1 and "made-up-edge" not in out["answer"]


def test_repeat_question_served_from_cache_with_zero_context_tokens(wf):
    first, second = wf.run(Q), wf.run(Q)
    assert not first["cache_hit"] and second["cache_hit"]
    assert second["answer"] == first["answer"] and second["context_tokens"] == 0
    assert second["baseline_tokens"] == first["baseline_tokens"] > 0


def test_cache_does_not_mix_different_drugs_or_hop_settings(wf):
    wf.run(Q)
    assert not wf.run("Which drugs interact with Lumarin?")["cache_hit"]
    assert not wf.run(Q, max_hops=1)["cache_hit"]


def test_hops_setting_changes_result(wf):
    q = "Does any drug that interacts with Zorvex require prior authorization, and under which rule?"
    assert "PA-101" in wf.run(q, max_hops=2)["answer"]
    assert "PA-101" not in wf.run(q, max_hops=1)["answer"]


def test_token_reduction_is_measured_and_reported_honestly(rag):
    wf = Workflow(rag, RedisSemanticCache(fakeredis.FakeRedis()))
    qs = [q["question"] for q in generate_questions()]
    r = measure_token_reduction(wf, qs, repeats=1)  # every question asked twice
    assert r["cache_hits"] == len(qs)
    # Half of all traffic is repeats, so the cache pushes the overall saving past 40%.
    assert r["overall_reduction_pct"] >= 40
    # Pruning and compact lines alone save little on this tiny synthetic corpus.
    assert 0 < r["no_cache_reduction_pct"] < 10


def test_no_cache_figure_ignores_a_prewarmed_cache(rag):
    qs = [q["question"] for q in generate_questions()]
    cold = measure_token_reduction(Workflow(rag, RedisSemanticCache(fakeredis.FakeRedis())), qs, repeats=0)
    warm_cache = RedisSemanticCache(fakeredis.FakeRedis())
    Workflow(rag, warm_cache).run(qs[0])  # warm one entry first
    warm = measure_token_reduction(Workflow(rag, warm_cache), qs, repeats=0)
    assert warm["cache_hits"] == 1
    assert warm["no_cache_reduction_pct"] == pytest.approx(cold["no_cache_reduction_pct"], abs=1.0)


def test_telemetry_summary(wf):
    wf.run(Q); wf.run(Q); wf.run("Can I take Zorvex?")
    s = wf.telemetry.summary()
    assert s["queries"] == 3 and s["refused"] == 1 and s["cache_hit_ratio"] == pytest.approx(1 / 3)
