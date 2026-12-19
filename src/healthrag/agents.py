"""Observability, SRE and RCA agents. All rule-based: no LLM is involved.

- ObservabilityAgent: turns each finished request into one telemetry event.
- SREAgent: admits or sheds requests, caps graph hops when slow, opens a circuit
  breaker when requests keep failing, and emits an alert on every state change.
- RCAAgent: on an alert or a failed request, correlates recent telemetry into a
  markdown report with a heuristic probable cause and templated remediation steps.
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .telemetry import TelemetryStore


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile; 0.0 for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)]


# ---- Observability ---------------------------------------------------------
class ObservabilityAgent:
    def __init__(self, telemetry: TelemetryStore) -> None:
        self.telemetry = telemetry

    def observe(self, state: dict) -> dict:
        """One event per request. Holds the redacted question only, never the original."""
        stage_ms = state.get("stage_ms", {})
        outcome = ("error" if state.get("error") else "shed" if state.get("shed")
                   else "blocked" if state.get("blocked") else "refused" if state.get("refusal")
                   else "answered")
        return self.telemetry.record({
            "question": state.get("redacted", ""), "outcome": outcome,
            "refused": outcome == "refused", "cache_hit": state.get("cache_hit", False),
            "latency_ms": round(sum(stage_ms.values()), 3), "stage_ms": stage_ms,
            "context_tokens": state.get("context_tokens", 0),
            "baseline_tokens": state.get("baseline_tokens", 0),
            "phi_kinds": state.get("phi_found", []), "dropped_lines": len(state.get("dropped", [])),
            "block_category": state.get("block_category"), "max_hops": state.get("max_hops"),
            "sre_state": state.get("sre_state"), "cache_error": state.get("cache_error"),
            "error": state.get("error"), "error_stage": state.get("error_stage"),
        })


# ---- SRE -------------------------------------------------------------------
@dataclass
class SREConfig:
    p95_threshold_ms: float = 2500.0  # above this the service is "degraded"
    window: int = 50  # recent served requests considered
    min_samples: int = 10  # needed before p95 / error rate are trusted
    error_rate_threshold: float = 0.5  # window error rate that opens the circuit
    consecutive_failures: int = 5  # failures in a row that open the circuit
    cooldown_s: float = 30.0  # open -> half-open after this long
    max_in_flight: int = 100  # requests being processed at once
    degraded_max_hops: int = 1  # hop cap while degraded


@dataclass
class Decision:
    allow: bool
    state: str  # normal | degraded | open | half_open
    reason: str | None = None
    hop_cap: int | None = None


@dataclass
class Alert:
    kind: str  # degraded | open | recovered
    reason: str
    ts: float
    p95_ms: float
    error_rate: float


class SREAgent:
    def __init__(self, config: SREConfig | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = config or SREConfig()
        self.clock = clock
        self._lock = threading.Lock()
        self._lat: deque[float] = deque(maxlen=self.cfg.window)
        self._ok: deque[bool] = deque(maxlen=self.cfg.window)
        self._streak = 0
        self.state = "normal"
        self._opened_at = 0.0
        self._probe_out = False
        self.in_flight = 0
        self.alerts: list[Alert] = []

    def admit(self) -> Decision:
        """Decide whether to take a request. Call release() afterwards if allow is true."""
        with self._lock:
            if self.state == "open":
                if self.clock() - self._opened_at >= self.cfg.cooldown_s:
                    self.state, self._probe_out = "half_open", False
                else:
                    return Decision(False, "open", "circuit open: recent requests keep failing")
            if self.state == "half_open":
                if self._probe_out:
                    return Decision(False, "half_open", "circuit half-open: probe request in progress")
                self._probe_out = True
            elif self.in_flight >= self.cfg.max_in_flight:
                return Decision(False, self.state, f"overloaded: {self.in_flight} requests in flight")
            self.in_flight += 1
            cap = self.cfg.degraded_max_hops if self.state == "degraded" else None
            return Decision(True, self.state, hop_cap=cap)

    def release(self) -> None:
        with self._lock:
            self.in_flight = max(0, self.in_flight - 1)

    def record(self, latency_ms: float, ok: bool) -> Alert | None:
        """Feed one served request's outcome. Returns an alert if the state changed."""
        with self._lock:
            self._lat.append(latency_ms)
            self._ok.append(ok)
            self._streak = 0 if ok else self._streak + 1
            prev = self.state
            if prev == "half_open":
                self._probe_out = False
                if ok:
                    self._lat.clear(); self._ok.clear(); self._streak = 0
                    return self._move("normal", "probe request succeeded")
                return self._move("open", "probe request failed", force=True)
            n = len(self._ok)
            err = self._error_rate()
            if self._streak >= self.cfg.consecutive_failures or (
                    n >= self.cfg.min_samples and err >= self.cfg.error_rate_threshold):
                return self._move("open", f"{self._streak} consecutive failures, window error rate {err:.0%}")
            p95 = percentile(list(self._lat), 95)
            if n >= self.cfg.min_samples and p95 > self.cfg.p95_threshold_ms:
                return self._move("degraded", f"p95 latency {p95:.0f} ms above {self.cfg.p95_threshold_ms:.0f} ms")
            if prev == "degraded":
                return self._move("normal", f"p95 latency back to {p95:.0f} ms")
            return None

    def _error_rate(self) -> float:
        return 1 - sum(self._ok) / len(self._ok) if self._ok else 0.0

    def _move(self, new: str, reason: str, force: bool = False) -> Alert | None:
        if new == self.state and not force:
            return None
        self.state = new
        if new == "open":
            self._opened_at = self.clock()
        alert = Alert("recovered" if new == "normal" else new, reason, time.time(),
                      percentile(list(self._lat), 95), self._error_rate())
        self.alerts.append(alert)
        return alert


# ---- RCA -------------------------------------------------------------------
REMEDIATION = {
    "errors": ["Fix or roll back the failing stage; the traceback type and message are listed above.",
               "Keep the circuit breaker enabled until the failure stops reproducing."],
    "slow_stage": ["Lower max_hops or top_k_edges to reduce work in the slow stage.",
                   "Check the stage's dependency (graph size, Redis latency) for recent change."],
    "shed": ["Scale out, or raise SREConfig.max_in_flight if the host has headroom.",
             "Check for a traffic spike or retry storm from clients."],
    "cache_errors": ["Check REDIS_URL and that Redis is reachable; requests continued without the cache.",
                     "Expect higher token use and latency while the cache is down."],
}


class RCAAgent:
    def __init__(self, telemetry: TelemetryStore, out_dir: str | Path | None = None,
                 min_interval_s: float = 30.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.telemetry, self.out_dir = telemetry, Path(out_dir) if out_dir else None
        self.min_interval_s, self.clock = min_interval_s, clock
        self.reports: list[dict] = []
        self._last = -math.inf

    def investigate(self, trigger: str, detail: str, window: int = 50) -> dict | None:
        """Write a report, unless one was written less than min_interval_s ago."""
        now = self.clock()
        if now - self._last < self.min_interval_s:
            return None
        self._last = now
        events = self.telemetry.events[-window:]
        markdown = self._render(trigger, detail, events)
        path = None
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            path = self.out_dir / f"rca_{len(self.reports) + 1:03d}_{trigger}.md"
            path.write_text(markdown)
        report = {"trigger": trigger, "markdown": markdown, "path": str(path) if path else None}
        self.reports.append(report)
        return report

    def _render(self, trigger: str, detail: str, events: list[dict]) -> str:
        n = len(events)
        served = [e for e in events if e.get("outcome") in ("answered", "error")]
        lats = [e["latency_ms"] for e in served]
        outcomes = Counter(e.get("outcome", "?") for e in events)
        errors = Counter((e.get("error_stage"), (e.get("error") or "").split(":")[0], e.get("error"))
                         for e in events if e.get("error"))
        cache_errs = sum(1 for e in events if e.get("cache_error"))
        causes: list[tuple[str, str]] = []

        for (stage, etype, msg), count in errors.most_common(3):
            causes.append(("errors", f"{count} request(s) failed in stage `{stage}` with `{msg}`."))
        if outcomes["shed"]:
            causes.append(("shed", f"{outcomes['shed']} request(s) were shed by the SRE agent."))
        if cache_errs:
            causes.append(("cache_errors", f"{cache_errs} request(s) hit a cache backend error."))
        stage_rows, slow_note = self._stage_table(served)
        if slow_note and trigger == "degraded":
            causes.append(("slow_stage", slow_note))

        out = [f"# Root cause analysis: {trigger}", "",
               f"**Trigger:** {detail}", f"**Events analysed:** last {n} request(s).", "",
               "## Telemetry summary",
               f"- Outcomes: {', '.join(f'{k}={v}' for k, v in sorted(outcomes.items())) or 'none'}",
               f"- Latency (served): p50 {percentile(lats, 50):.1f} ms, p95 {percentile(lats, 95):.1f} ms",
               f"- Cache hit ratio: {sum(bool(e.get('cache_hit')) for e in events) / n:.0%}" if n else "- No events",
               "", "## Mean time per stage (served requests)", *stage_rows, "",
               "## Probable cause (heuristic: rules over the telemetry above)"]
        out += [f"- {text}" for _, text in causes] or ["- No clear cause found in the recent telemetry."]
        out += ["", "## Remediation"]
        steps = [s for kind in dict.fromkeys(k for k, _ in causes) for s in REMEDIATION[kind]]
        out += [f"{i}. {s}" for i, s in enumerate(steps or ["Collect more telemetry and re-run."], 1)]
        return "\n".join(out) + "\n"

    @staticmethod
    def _stage_table(events: list[dict]) -> tuple[list[str], str | None]:
        timed = [e for e in events if e.get("stage_ms")]  # failed requests have no timings
        totals: Counter = Counter()
        for e in timed:
            totals.update(e["stage_ms"])
        if not totals:
            return ["_no stage timings_"], None
        rows = ["| stage | mean ms |", "|---|---|"]
        rows += [f"| {s} | {t / len(timed):.2f} |" for s, t in totals.most_common()]
        top, top_ms = totals.most_common(1)[0]
        share = top_ms / sum(totals.values())
        return rows, f"Stage `{top}` takes {share:.0%} of request time ({top_ms / len(timed):.2f} ms on average)."
