#!/usr/bin/env python3
"""Mem0G debug utility to validate vector and graph paths."""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Allow imports from the project root
sys.path.append(str(Path(__file__).resolve().parents[3]))

from mem0 import Memory  # type: ignore

from src.mem0 import Mem0G
from src.mem0_utils import get_mem0_config

LOGGER = logging.getLogger("mem0g.debug")


def configure_logging(verbose: bool) -> None:
    """Configure logging based on verbosity."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mem0G graph and vector sanity checks")
    parser.add_argument("--collection", default="mem0g_debug_collection", help="Qdrant collection name")
    parser.add_argument("--user", default="mem0g_debug_user", help="User identifier used for the run")
    parser.add_argument("--qdrant-host", dest="qdrant_host", default=None, help="Override Qdrant host")
    parser.add_argument("--qdrant-port", dest="qdrant_port", type=int, default=6333, help="Override Qdrant port")
    parser.add_argument("--memgraph-url", dest="memgraph_url", default=None, help="Override Memgraph bolt URL")
    parser.add_argument("--memgraph-username", dest="memgraph_username", default=None, help="Override Memgraph username")
    parser.add_argument("--memgraph-password", dest="memgraph_password", default=None, help="Override Memgraph password")
    parser.add_argument("--skip-add", action="store_true", help="Skip adding sample memories")
    parser.add_argument("--skip-search", action="store_true", help="Skip search validation")
    parser.add_argument("--reset", action="store_true", help="Reset the user namespace before running")
    parser.add_argument("--sleep", type=float, default=1.0, help="Seconds to wait between insert and search")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    return parser.parse_args()


def print_header(title: str) -> None:
    border = "=" * 60
    print(f"\n{border}\n{title}\n{border}")


def summarize_records(label: str, raw: Any) -> None:
    """Render a concise view of both vector hits and relations."""
    if raw is None:
        print(f"{label}: no data returned")
        return

    if isinstance(raw, dict):
        results = raw.get("results", [])
        relations = raw.get("relations", [])
    elif isinstance(raw, list):
        results = raw
        relations = []
    else:
        print(f"{label}: unexpected payload type {type(raw)}")
        return

    print(f"{label}: {len(results)} vector hits, {len(relations)} relations")

    for idx, item in enumerate(results[:5], start=1):
        memory_text = item.get("memory") or item.get("value") or ""
        score = item.get("score")
        identifier = item.get("id")
        print(f"  [{idx}] score={score} id={identifier}\n      {memory_text}")

    for idx, relation in enumerate(relations[:5], start=1):
        source = relation.get("source")
        rel = relation.get("relation")
        target = relation.get("target")
        print(f"  (relation {idx}) {source} --[{rel}]--> {target}")


def add_sample_memories(mem0g: Mem0G) -> None:
    """Insert a fixed mini knowledge graph for validation."""
    samples = [
        {
            "text": "Alice Johnson leads Project Atlas at Contoso Labs.",
            "metadata": {"topic": "team", "entity": "Alice Johnson"},
        },
        {
            "text": "Project Atlas is a research effort located in Berlin, Germany.",
            "metadata": {"topic": "project", "location": "Berlin"},
        },
        {
            "text": "Bob Smith collaborates with Alice Johnson on Project Atlas.",
            "metadata": {"topic": "team", "entity": "Bob Smith"},
        },
        {
            "text": "Contoso Labs is a subsidiary of Wide World Importers.",
            "metadata": {"topic": "org", "entity": "Contoso Labs"},
        },
    ]

    print_header("Step 4: Insert sample memories")
    for entry in samples:
        LOGGER.info("Adding memory: %s", entry["text"])
        try:
            mem0g.add_memory(entry["text"], metadata=entry.get("metadata"))
            print(f"✓ Added: {entry['text']}")
        except Exception as exc:
            print(f"✗ Failed to add: {entry['text']}")
            LOGGER.exception("Add failed: %s", exc)


def validate_search(mem0g: Mem0G, user_id: str, queries: List[str], delay: float) -> None:
    """Run a set of searches and display both chunks and relations."""
    print_header("Step 6: Search checks")
    time.sleep(max(delay, 0.0))

    for query in queries:
        print(f"\nQuery: {query}")
        try:
            evidences = mem0g.retrieve(query, top_k=5)
            print(f"  Evidence objects: {len(evidences)}")
            for idx, evidence in enumerate(evidences, start=1):
                print(f"    [{idx}] {evidence.content}")
            raw = mem0g.mem0.search(query, user_id=user_id, limit=5)
            summarize_records("  Raw search", raw)
        except Exception as exc:
            print(f"✗ Search failed: {exc}")
            LOGGER.exception("Search exception")


def reset_namespace(mem0g: Mem0G, user_id: str) -> None:
    try:
        mem0g.reset()
        print(f"✓ Reset memory for user {user_id}")
    except NotImplementedError:
        print("⚠ Reset not supported by backend")
    except Exception as exc:
        print(f"✗ Reset failed: {exc}")
        LOGGER.exception("Reset failed")


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)

    print_header("Step 1: Build configuration")
    try:
        mem0_config = get_mem0_config(
            collection_name=args.collection,
            qdrant_host=args.qdrant_host,
            qdrant_port=args.qdrant_port,
            include_graph=True,
            memgraph_url=args.memgraph_url,
            memgraph_username=args.memgraph_username,
            memgraph_password=args.memgraph_password,
        )
    except Exception as exc:
        print(f"✗ Failed to load configuration: {exc}")
        LOGGER.exception("Configuration error")
        sys.exit(1)

    print("Configuration preview:")
    print(mem0_config)

    print_header("Step 2: Initialize Mem0G")
    try:
        mem0_instance = Memory.from_config(mem0_config)
        mem0g = Mem0G(mem0_instance)
        mem0g.user_id = args.user  # override default ingest user for isolation
        print("✓ Mem0G initialized")
    except Exception as exc:
        print(f"✗ Failed to initialize Mem0G: {exc}")
        LOGGER.exception("Initialization error")
        sys.exit(1)

    if args.reset:
        print_header("Step 3: Reset namespace")
        reset_namespace(mem0g, args.user)

    print_header("Step 3: Inspect existing data")
    try:
        existing = mem0g.mem0.get_all(user_id=args.user, limit=20)
        summarize_records("Existing", existing)
    except Exception as exc:
        print(f"✗ Failed to inspect existing data: {exc}")
        LOGGER.exception("Inspection error")

    if not args.skip_add:
        add_sample_memories(mem0g)
    else:
        print("Skipping inserts as requested")

    print_header("Step 5: Inspect data after inserts")
    try:
        updated = mem0g.mem0.get_all(user_id=args.user, limit=20)
        summarize_records("Updated", updated)
    except Exception as exc:
        print(f"✗ Failed to fetch updated data: {exc}")
        LOGGER.exception("Post-insert inspection error")

    if not args.skip_search:
        validate_search(
            mem0g,
            args.user,
            queries=[
                "Project Atlas",
                "Where is Project Atlas located?",
                "Alice Johnson",
            ],
            delay=args.sleep,
        )
    else:
        print("Skipping search validation as requested")

    print_header("Step 7: Debug completed")


if __name__ == "__main__":
    main()
