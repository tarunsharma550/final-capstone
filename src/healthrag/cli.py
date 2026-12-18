"""Command line: generate data, build the index, ask questions, evaluate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Settings
from .datagen import load_documents, write_all
from .evaluate import evaluate
from .pipeline import GraphRAG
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
    elif args.cmd == "eval":
        questions = json.loads((Path(args.data) / "questions.json").read_text())
        print(json.dumps(evaluate(GraphRAG.load(store, settings), questions), indent=2))
    return 0
