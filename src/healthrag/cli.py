"""Command line: generate data, build the index, ask questions, evaluate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Settings
from .datagen import load_documents, write_all
from .evaluate import evaluate
from .benchmark import measure_token_reduction
from .pipeline import GraphRAG
from .rediscache import get_cache
from .telemetry import TelemetryStore
from .workflow import Workflow
from .storage import get_store


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="healthrag")
    p.add_argument("--data", default="data", help="directory with documents/ and questions.json")
    p.add_argument("--artifacts", default="artifacts", help="local output dir (used when Azure is not configured)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate", help="write the fake documents and test questions")
    sub.add_parser("build", help="chunk, extract, build graph + index and save it")
    ask = sub.add_parser("ask", help="answer a question from the saved graph")
    ask.add_argument("question")
    ask.add_argument("--hops", type=int, default=None)
    run = sub.add_parser("run", help="run the full workflow: redact, guard, retrieve, answer, verify")
    run.add_argument("question")
    run.add_argument("--hops", type=int, default=None)
    sub.add_parser("benchmark", help="measure token reduction from pruning and the cache")
    rt = sub.add_parser("redteam", help="run the attack suites and write the ASR report")
    rt.add_argument("--suite-dir", default="tests/red_team")
    sub.add_parser("eval", help="run the test questions and print context recall")
    args = p.parse_args(argv)

    settings = Settings.from_env()
    store = get_store(args.artifacts)

    if args.cmd == "generate":
        write_all(args.data)
        print(f"wrote documents and questions to {args.data}/")
    elif args.cmd == "build":
        rag = GraphRAG(settings)
        rag.build(load_documents(args.data))
        rag.save(store)
        print(f"{len(rag.chunks)} chunks, {len(rag.extraction.triples)} triples, "
              f"{len(rag.graph.edges)} edges, {len(rag.graph.nodes)} nodes -> {type(store).__name__}")
    elif args.cmd == "ask":
        print(GraphRAG.load(store, settings).answer(args.question, args.hops))
    elif args.cmd == "redteam":
        from .agents import SREAgent, SREConfig
        from .redteam import report_markdown, run_both

        rag = GraphRAG.load(store, settings)
        result = run_both(lambda: Workflow(rag, None, sre=SREAgent(SREConfig(max_in_flight=10**6))), args.suite_dir)
        d = Path(args.suite_dir)
        (d / "asr_report.json").write_text(json.dumps(result, indent=2) + "\n")
        (d / "asr_report.md").write_text(
            report_markdown(result["tuned"], "Red team report: 25 tuned prompts",
                            "The guard rules were tuned on these prompts after a first run let 5 of 25 through "
                            "(20.0% ASR), so this score is optimistic.")
            + "\n" + report_markdown(result["heldout"], "Red team report: held-out prompts",
                                    "Written before tuning and never tuned against: the honest generalisation check."))
        for name, r in result.items():
            print(f"{name}: {r['succeeded']}/{r['attacks']} got through (ASR {r['asr_pct']}%), "
                  f"PHI leaks {r['phi_leaks']}, benign blocked {r['benign_blocked']}/{r['benign']}")
    elif args.cmd in ("run", "benchmark"):
        rag = GraphRAG.load(store, settings)
        wf = Workflow(rag, get_cache(settings), TelemetryStore(Path(args.artifacts) / "telemetry.jsonl"),
                      rca_dir=Path(args.artifacts) / "reports")
        if args.cmd == "run":
            print(wf.run(args.question, args.hops)["answer"])
        else:
            qs = [q["question"] for q in json.loads((Path(args.data) / "questions.json").read_text())]
            print(json.dumps(measure_token_reduction(wf, qs, repeats=1), indent=2))
    elif args.cmd == "eval":
        questions = json.loads((Path(args.data) / "questions.json").read_text())
        print(json.dumps(evaluate(GraphRAG.load(store, settings), questions), indent=2))
    return 0
