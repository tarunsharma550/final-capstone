import threading

import pytest

from healthrag import GraphRAG
from healthrag.agents import SREAgent, SREConfig, percentile
from healthrag.datagen import generate_documents
from healthrag.workflow import ERROR_MESSAGE, SHED_MESSAGE, Workflow


class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


def sre(**kw):
    clock = Clock()
    cfg = SREConfig(**{"min_samples": 5, "window": 5, "p95_threshold_ms": 100,
                       "consecutive_failures": 3, "cooldown_s": 30, **kw})
    return SREAgent(cfg, clock), clock


def test_percentile():
    assert percentile([], 95) == 0.0
    assert percentile(list(range(1, 101)), 95) == 95


def test_slow_requests_degrade_then_recover():
    s, _ = sre()
    alerts = [s.record(500, True) for _ in range(5)]
    assert [a.kind for a in alerts if a] == ["degraded"]
    d = s.admit()
    assert d.allow and d.state == "degraded" and d.hop_cap == 1
    s.release()
    recovered = [s.record(10, True) for _ in range(5)]
    assert [a.kind for a in recovered if a] == ["recovered"] and s.state == "normal"


def test_no_alert_before_min_samples():
    s, _ = sre()
    assert [s.record(500, True) for _ in range(4)] == [None] * 4


def test_consecutive_failures_open_the_circuit_and_shed_traffic():
    s, _ = sre()
    s.record(5, False); s.record(5, False)
    alert = s.record(5, False)
    assert alert.kind == "open"
    d = s.admit()
    assert not d.allow and "circuit open" in d.reason


def test_error_rate_opens_circuit_without_a_failure_streak():
    s, _ = sre(min_samples=10, window=10, consecutive_failures=99)
    alerts = [s.record(5, i % 2 == 0) for i in range(10)]  # fail, ok, fail, ok ...
    assert alerts[-1] and alerts[-1].kind == "open"


def test_half_open_probe_closes_or_reopens():
    s, clock = sre()
    for _ in range(3): s.record(5, False)
    clock.t = 31
    assert s.admit().allow and s.state == "half_open"
    assert not s.admit().allow  # only one probe at a time
    s.release()
    assert s.record(5, True).kind == "recovered" and s.state == "normal"

    for _ in range(3): s.record(5, False)
    clock.t = 100
    assert s.admit().allow
    assert s.record(5, False).kind == "open"
    assert not s.admit().allow


def test_in_flight_limit_sheds_and_release_frees_a_slot():
    s, _ = sre(max_in_flight=2)
    assert s.admit().allow and s.admit().allow
    d = s.admit()
    assert not d.allow and "overloaded" in d.reason
    assert s.in_flight == 2  # a rejected request takes no slot
    s.release()
    assert s.admit().allow


def test_in_flight_limit_holds_under_threads():
    s, _ = sre(max_in_flight=10)
    results = []
    def worker(): results.append(s.admit().allow)
    threads = [threading.Thread(target=worker) for _ in range(60)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert sum(results) == 10


# ---- inside the workflow ---------------------------------------------------
@pytest.fixture
def fresh_rag():
    r = GraphRAG(); r.build(generate_documents()); return r


def test_degraded_mode_caps_hops_in_the_workflow(fresh_rag):
    s, _ = sre(min_samples=1, window=1, p95_threshold_ms=0)  # any latency counts as slow
    wf = Workflow(fresh_rag, sre=s)
    q = "Does any drug that interacts with Zorvex require prior authorization, and under which rule?"
    first = wf.run(q)
    assert "PA-101" in first["answer"] and s.state == "degraded"
    second = wf.run(q)
    assert second["max_hops"] == 1 and "PA-101" not in second["answer"]


def test_shed_requests_are_not_processed_or_counted(fresh_rag):
    s, _ = sre(max_in_flight=0)
    wf = Workflow(fresh_rag, sre=s)
    out = wf.run("Which drugs interact with Zorvex?")
    assert out["outcome"] == "shed" and out["answer"] == SHED_MESSAGE
    assert "edges" not in out and s.in_flight == 0 and len(s._ok) == 0
    assert wf.telemetry.events[-1]["outcome"] == "shed"


def test_failing_stage_opens_circuit_and_slot_is_always_released(fresh_rag, monkeypatch, tmp_path):
    from healthrag.agents import RCAAgent
    s, _ = sre()
    wf = Workflow(fresh_rag, sre=s)
    wf.rca = RCAAgent(wf.telemetry, tmp_path, min_interval_s=0)
    monkeypatch.setattr(wf, "_retrieve", lambda state: (_ for _ in ()).throw(RuntimeError("graph backend down")))
    wf.graph = wf._build()
    outs = [wf.run("Which drugs interact with Zorvex?") for _ in range(3)]
    assert all(o["outcome"] == "error" and o["answer"] == ERROR_MESSAGE for o in outs)
    assert outs[0]["error_stage"] == "retrieve" and s.in_flight == 0
    assert s.state == "open"
    assert wf.run("Which drugs interact with Zorvex?")["outcome"] == "shed"
    # RCA: two error reports, then one when the circuit opened, each written to disk
    assert [r["trigger"] for r in wf.rca.reports] == ["error", "error", "open"]
    text = (tmp_path / "rca_003_open.md").read_text()
    assert "retrieve" in text and "graph backend down" in text
