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
from src.benchmark_utils import load_benchmark_data, parse_instance_indices
from src.llm_interface import OpenAIClient
from src.adaptors import SingleTurnAdaptor, IterativeAdaptor, PlanAndActAdaptor, AdaptorResult
from MemoryAgentBench.utils.templates import get_template

logger = get_logger()

def evaluate_adaptor(name: str, adaptor, questions: list, limit: int) -> list:
    results = []
    target_questions = questions if limit == -1 else questions[:limit]
    total = len(target_questions)
    
    # 这里的 query_template 中的记忆体形式待确认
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

def evaluate_one_instance(
    instance_idx: int, 
    adaptors_to_run: List[str], 
    limit: int, 
    output_suffix: str = "",
    api_key: Optional[str] = None, 
    base_url: Optional[str] = None
):
    logger.info(f"=== Evaluating Instance {instance_idx} (MIRIX) ===")
    data_path = "MemoryAgentBench/data/Accurate_Retrieval-00000-of-00001.parquet"
    
    try:
        data = load_benchmark_data(data_path, instance_idx)
    except Exception as e:
        logger.error(f"Error loading instance {instance_idx}: {e}")
        return
        
    questions = list(data["questions"])

    user_id = f"mirix_acc_ret_{instance_idx}"
    logger.info(f"Using user_id: {user_id} for evaluation")
    
    # Initialize MIRIX Client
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
    
    if "all" in adaptors_to_run or "R1" in adaptors_to_run:
        results["R1"] = evaluate_adaptor("R1", SingleTurnAdaptor(llm, memory_system), questions, limit)
    if "all" in adaptors_to_run or "R2" in adaptors_to_run:
        results["R2"] = evaluate_adaptor("R2", IterativeAdaptor(llm, memory_system), questions, limit)
    if "all" in adaptors_to_run or "R3" in adaptors_to_run:
        results["R3"] = evaluate_adaptor("R3", PlanAndActAdaptor(llm, memory_system), questions, limit)

    final_report = {
        "dataset": "Accurate_Retrieval",
        "backend": "mirix",
        "instance_idx": instance_idx,
        "results": results
    }
    
    output_dir = Path("out/mirix")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    filename = f"mirix_acc_ret_results_{instance_idx}"
    if output_suffix:
        filename += f"_{output_suffix}"
    filename += ".json"
    output_file = output_dir / filename
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)
        
    logger.info(f"Instance {instance_idx} Finished. Results saved to {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate Adaptors on MemoryAgentBench with MIRIX")
    parser.add_argument("--adaptor", nargs='+', default=["all"], choices=["R1", "R2", "R3", "all"], help="Adaptors to run")
    parser.add_argument("--limit", type=int, default=1, help="Number of questions to run (-1 for all)")
    parser.add_argument("--instance_idx", type=str, default="0", help="Index range (e.g., '0-5', '1,3')")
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
