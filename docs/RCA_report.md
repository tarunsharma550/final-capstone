> **Fault-injection drill, not a production incident.** The `retrieve` stage was made to raise
> `RuntimeError("graph backend unavailable")` so the SRE circuit breaker would open. The report
> below is the unedited output of the RCA agent (`healthrag.agents.RCAAgent`) at that moment.
> Regenerate with `PYTHONPATH=src python scripts/generate_rca_report.py`.

# Root cause analysis: open

**Trigger:** 3 consecutive failures, window error rate 43%
**Events analysed:** last 7 request(s).

## Telemetry summary
- Outcomes: answered=4, error=3
- Latency (served): p50 7.8 ms, p95 10.3 ms
- Cache hit ratio: 0%

## Mean time per stage (served requests)
| stage | mean ms |
|---|---|
| verify | 5.55 |
| retrieve | 1.37 |
| finalize | 0.92 |
| redact | 0.79 |
| red_team | 0.09 |
| synthesize | 0.01 |
| guard | 0.01 |
| cache_lookup | 0.00 |
| sre_gate | 0.00 |

## Probable cause (heuristic: rules over the telemetry above)
- 3 request(s) failed in stage `retrieve` with `RuntimeError: graph backend unavailable`.

## Remediation
1. Fix or roll back the failing stage; the traceback type and message are listed above.
2. Keep the circuit breaker enabled until the failure stops reproducing.
