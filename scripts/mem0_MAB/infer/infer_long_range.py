
import argparse
import json
import sys
from pathlib import Path
from typing import List
from mem0 import Memory

sys.path.append(str(Path(__file__).resolve().parents[3]))

from src.mem0 import Mem0
from src.logger import get_logger
from src.config import get_config
from src.mem0_utils import get_mem0_config
from src.benchmark_utils import parse_instance_indices
from src.llm_interface import OpenAIClient
from src.adaptors import SingleTurnAdaptor, IterativeAdaptor, PlanAndActAdaptor, AdaptorResult
from MemoryAgentBench.utils.templates import get_template

logger = get_logger()


def evaluate_adaptor(name: str, adaptor, questions: list, limit: int) -> list:
    results = []
    target_questions = questions if limit == -1 else questions[:limit]
    total = len(target_questions)

    query_template = get_template('ruler_qa', 'query', 'rag_agent')
    for i, q in enumerate(target_questions):
        logger.info(f"[{name}] Running Q{i+1}/{total}: {q}")
        formatted_q = query_template.format(question=q)
        try:
            res: AdaptorResult = adaptor.run(formatted_q)
            results.append({
                "question": q,
                "answer": res.answer,
                "steps": res.steps_taken,
                "tokens": res.token_consumption,
                "replan": res.replan_count
            })
        except Exception as e:
            logger.error(f"[{name}] Failed on Q{i+1}: {e}")
            results.append({"question": q, "error": str(e)})
    return results


def evaluate_one_instance(instance_idx: int, adaptors_to_run: List[str], limit: int, output_suffix: str = "", qdrant_host: str = None, qdrant_port: int = 6333):
    logger.info(f"=== Evaluating Long_Range_Understanding Instance {instance_idx} (Mem0) ===")

    data_path = f"MemoryAgentBench/preview_samples/Long_Range_Understanding/instance_{instance_idx}.json"
    if not Path(data_path).exists():
        logger.error(f"Data file not found: {data_path}")
        return

    try:
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        logger.error(f"Error loading instance {instance_idx}: {e}")
        return

    questions = list(data.get("questions", []))

    collection_name = f"mem0_long_range_{instance_idx}"
    logger.info(f"Using collection: {collection_name} for evaluation")

    mem0_config = get_mem0_config(collection_name, qdrant_host, qdrant_port)
    try:
        mem0_inst = Memory.from_config(mem0_config)
    except Exception as e:
        logger.error(f"Failed to initialize Mem0: {e}")
        return

    memory = Mem0(mem0_inst)

    conf = get_config()
    llm = OpenAIClient(
        api_key=conf.llm.get("api_key"),
        base_url=conf.llm.get("base_url"),
        model=conf.llm.get("model")
    )

    results = {}

    if "all" in adaptors_to_run or "R1" in adaptors_to_run:
        results["R1"] = evaluate_adaptor("R1", SingleTurnAdaptor(llm, memory), questions, limit)
    if "all" in adaptors_to_run or "R2" in adaptors_to_run:
        results["R2"] = evaluate_adaptor("R2", IterativeAdaptor(llm, memory), questions, limit)
    if "all" in adaptors_to_run or "R3" in adaptors_to_run:
        results["R3"] = evaluate_adaptor("R3", PlanAndActAdaptor(llm, memory), questions, limit)

    final_report = {
        "dataset": "Long_Range_Understanding",
        "backend": "mem0",
        "instance_idx": instance_idx,
        "results": results
    }

    output_dir = Path("out/mem0")
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = f"mem0_long_range_results_{instance_idx}"
    if output_suffix:
        filename += f"_{output_suffix}"
    filename += ".json"
    output_file = output_dir / filename

    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(final_report, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Failed to write results: {e}")
        return

    logger.info(f"Instance {instance_idx} finished. Results saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Long_Range_Understanding with Mem0")
    parser.add_argument("--adaptor", nargs='+', default=["all"], choices=["R1", "R2", "R3", "all"], help="Adaptors to run")
    parser.add_argument("--limit", type=int, default=5, help="Number of questions to run (-1 for all)")
    parser.add_argument("--instance_idx", type=str, default="0", help="Index range (e.g., '0-39')")
    parser.add_argument("--output_suffix", type=str, default="", help="Suffix for output filename")
    parser.add_argument('--qdrant_host', type=str, default=None, help='Qdrant host')
    parser.add_argument('--qdrant_port', type=int, default=6333, help='Qdrant port')

    args = parser.parse_args()

    indices = parse_instance_indices(args.instance_idx)
    logger.info(f"Target instances: {indices}")
    logger.info(f"Target adaptors: {args.adaptor}")

    for idx in indices:
        evaluate_one_instance(idx, args.adaptor, args.limit, args.output_suffix, args.qdrant_host, args.qdrant_port)


if __name__ == "__main__":
    main()
