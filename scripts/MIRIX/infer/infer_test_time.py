import argparse
import json
import sys
import os
from pathlib import Path
from typing import List, Optional

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parents[3]))

try:
    from MIRIX.remote_client import MirixClient
except ImportError:
    try:
        from mirix.client.remote_client import MirixClient
    except ImportError:
        raise ImportError("Could not import MirixClient. Please ensure MIRIX package is available.")

from src.logger import get_logger
from src.config import get_config
from src.mirix import Mirix
from src.mirix_utils import get_mirix_config, get_mirix_connection_info
from src.benchmark_utils import parse_instance_indices
from src.llm_interface import OpenAIClient
from src.adaptors import SingleTurnAdaptor, IterativeAdaptor, PlanAndActAdaptor, AdaptorResult
from MemoryAgentBench.utils.templates import get_template

logger = get_logger()

def evaluate_adaptor(name: str, adaptor, questions: list, limit: int) -> list:
    results = []
    target_questions = questions if limit == -1 else questions[:limit]
    total = len(target_questions)

    query_template = get_template('ruler_qa', 'query', 'Agentic_memory')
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

def _augment_questions(instance_idx: int, questions: list) -> list:
    if instance_idx == 0:
        suffix = "\n\nInstruction: Based on the dialogue history, recommend 5 movies. Output their titles or IDs."
    else:
        suffix = "\n\nInstruction: Classify the intent of the user query based on the labeled examples in memory. Output ONLY the numeric Label ID."
    return [q + suffix for q in questions]

def evaluate_one_instance(
    instance_idx: int, 
    adaptors_to_run: List[str], 
    limit: int, 
    output_suffix: str = "",
    api_key: Optional[str] = None, 
    base_url: Optional[str] = None
):
    logger.info(f"=== Evaluating MIRIX Test_Time_Learning Instance {instance_idx} ===")

    data_path = f"MemoryAgentBench/preview_samples/Test_Time_Learning/instance_{instance_idx}.json"
    if not Path(data_path).exists():
        logger.error(f"Data file not found: {data_path}")
        return

    try:
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        logger.error(f"Error loading instance {instance_idx}: {e}")
        return

    original_questions = list(data.get("questions", []))
    augmented_questions = _augment_questions(instance_idx, original_questions)

    user_id = f"mirix_ttl_{instance_idx}"
    logger.info(f"Using user_id: {user_id} for evaluation")

    try:
        client = MirixClient(api_key=api_key, base_url=base_url)
        try:
             client.initialize_meta_agent(config=get_mirix_config())
        except Exception as e:
            logger.error(f"Meta agent initialization failed: {e}")
        memory_system = Mirix(client, user_id=user_id)
    except Exception as e:
        logger.error(f"Failed to initialize MIRIX: {e}")
        return

    conf = get_config()
    llm = OpenAIClient(
        api_key=conf.llm.get("api_key"),
        base_url=conf.llm.get("base_url"),
        model=conf.llm.get("model")
    )

    results = {}

    def _post_process(entries: list) -> list:
        target_originals = original_questions if limit == -1 else original_questions[:limit]
        for idx, entry in enumerate(entries):
            if idx < len(target_originals) and "question" in entry:
                entry["question"] = target_originals[idx]
        return entries

    if "all" in adaptors_to_run or "R1" in adaptors_to_run:
        r1_entries = evaluate_adaptor("R1", SingleTurnAdaptor(llm, memory_system), augmented_questions, limit)
        results["R1"] = _post_process(r1_entries)
    if "all" in adaptors_to_run or "R2" in adaptors_to_run:
        r2_entries = evaluate_adaptor("R2", IterativeAdaptor(llm, memory_system), augmented_questions, limit)
        results["R2"] = _post_process(r2_entries)
    if "all" in adaptors_to_run or "R3" in adaptors_to_run:
        r3_entries = evaluate_adaptor("R3", PlanAndActAdaptor(llm, memory_system), augmented_questions, limit)
        results["R3"] = _post_process(r3_entries)

    final_report = {
        "dataset": "Test_Time_Learning",
        "backend": "mirix",
        "instance_idx": instance_idx,
        "results": results
    }

    output_dir = Path("out/mirix")
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = f"mirix_ttl_results_{instance_idx}"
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
    parser = argparse.ArgumentParser(description="Evaluate Test_Time_Learning with MIRIX")
    parser.add_argument("--adaptor", nargs='+', default=["all"], choices=["R1", "R2", "R3", "all"], help="Adaptors to run")
    parser.add_argument("--limit", type=int, default=1, help="Number of questions to run (-1 for all)")
    parser.add_argument("--instance_idx", type=str, default="0", help="Index range (e.g., '0-5')")
    parser.add_argument("--output_suffix", type=str, default="", help="Suffix for output filename")
    parser.add_argument('--api_key', type=str, default=None, help='MIRIX API Key')
    parser.add_argument('--base_url', type=str, default=None, help='MIRIX Base URL')

    args = parser.parse_args()

    # Load connection info from config/config.yaml explicitly via utils
    mirix_conn = get_mirix_connection_info()
    
    # Determine API Key and Base URL: Args > Config
    api_key = args.api_key or mirix_conn.get("api_key")
    base_url = args.base_url or mirix_conn.get("base_url")
    
    indices = parse_instance_indices(args.instance_idx)
    logger.info(f"Target instances: {indices}")
    logger.info(f"Target adaptors: {args.adaptor}")

    # Set env vars if provided
    if api_key:
        os.environ["MIRIX_API_KEY"] = api_key

    for idx in indices:
        evaluate_one_instance(
            idx, 
            args.adaptor, 
            args.limit, 
            args.output_suffix,
            api_key=api_key,
            base_url=base_url
        )


if __name__ == "__main__":
    main()
