"""Fault-injection drill that produces docs/RCA_report.md with the real RCA agent.

Makes the retrieve stage raise, sends requests until the SRE circuit breaker opens, and
saves the report the RCA agent wrote at that moment. This is a drill on synthetic data,
not a production incident.

    PYTHONPATH=src python scripts/generate_rca_report.py
"""
import tempfile
from pathlib import Path

from healthrag import GraphRAG
from healthrag.agents import RCAAgent, SREAgent, SREConfig
from healthrag.datagen import generate_documents
from healthrag.telemetry import TelemetryStore
from healthrag.workflow import Workflow

HEADER = """\
> **Fault-injection drill, not a production incident.** The `retrieve` stage was made to raise
> `RuntimeError("graph backend unavailable")` so the SRE circuit breaker would open. The report
> below is the unedited output of the RCA agent (`healthrag.agents.RCAAgent`) at that moment.
> Regenerate with `PYTHONPATH=src python scripts/generate_rca_report.py`.

"""


def main() -> None:
    rag = GraphRAG(); rag.build(generate_documents())
    telemetry = TelemetryStore()
    out_dir = Path(tempfile.mkdtemp())
    wf = Workflow(rag, telemetry=telemetry, sre=SREAgent(SREConfig(consecutive_failures=3)))
    wf.rca = RCAAgent(telemetry, out_dir, min_interval_s=0)
    for _ in range(4):  # healthy traffic first, so the report has a baseline
        wf.run("Which drugs interact with Zorvex?")

    def failing(state):
        raise RuntimeError("graph backend unavailable")

    wf._retrieve = failing
    wf.graph = wf._build()
    for q in ("Which drugs interact with Lumarin?", "Which drugs interact with Quennix?",
              "In which conditions is Brelvan contraindicated?", "Which drugs interact with Veltora?"):
        wf.run(q)
    opened = [r for r in wf.rca.reports if r["trigger"] == "open"]
    assert opened, "circuit breaker did not open"
    Path("docs/RCA_report.md").write_text(HEADER + opened[0]["markdown"])
    print("wrote docs/RCA_report.md")


if __name__ == "__main__":
    main()
