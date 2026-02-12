import argparse
import json
import sys
from pathlib import Path
from typing import List
from mem0 import Memory

sys.path.append(str(Path(__file__).resolve().parents[3]))

# Import Mem0G wrapper
from src.mem0 import Mem0G
from src.logger import get_logger
from src.config import get_config
from src.mem0_utils import get_mem0_config
from src.benchmark_utils import parse_instance_indices
from src.llm_interface import OpenAIClient
# Import Adaptors
from src.adaptors import SingleTurnAdaptor, IterativeAdaptor, PlanAndActAdaptor, AdaptorResult
# Import Template
from MemoryAgentBench.utils.templates import template_manager

logger = get_logger()

def run_adaptor(name: str, adaptor, questions: list, limit: int) -> list:
    """
    Run a specific adaptor on a list of questions.
    """
    results = []
    target_questions = questions if limit == -1 else questions[:limit]
    total = len(target_questions)
    
    query_template = template_manager.get_template('ruler_qa', 'query', 'rag_agent')
    
    for i, q in enumerate(target_questions):
        logger.info(f"[{name}] Running Q{i+1}/{total}: {q}")
        
        formatted_q = query_template.format(question=q)
        
        try:
            # Run the adaptor
            res: AdaptorResult = adaptor.run(formatted_q)
            
            # Collect metrics
            results.append({
                "question": q,
                "answer": res.answer,
                "steps": res.steps_taken,
                "tokens": res.token_consumption,
                "replan": res.replan_count
            })
        except Exception as e:
            logger.error(f"[{name}] Failed on Q{i+1}: {e}", exc_info=True)
            results.append({
                "question": q, 
                "error": str(e),
                "answer": "Error"
            })
            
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
    qdrant_host: str = None, 
    qdrant_port: int = 6333,
    memgraph_url: str = None,
    memgraph_username: str = None,
    memgraph_password: str = None
):
    logger.info(f"=== Evaluating Test_Time_Learning Instance {instance_idx} (Mem0G - Graph) ===")
    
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

    # Construct collection name (must match ingest)
    collection_name = f"mem0g_ttl_{instance_idx}"
    user_id = f"mem0g_ttl_{instance_idx}" # Must match ingest user_id
    
    logger.info(f"Using collection: {collection_name}, user_id: {user_id}")
    
    # Initialize Mem0 with Graph config
    mem0_config = get_mem0_config(
        collection_name=collection_name, 
        qdrant_host=qdrant_host, 
        qdrant_port=qdrant_port,
        include_graph=True,
        memgraph_url=memgraph_url,
        memgraph_username=memgraph_username,
        memgraph_password=memgraph_password
    )
    
    try:
        # Initialize the underlying Mem0 library
        mem0_inst = Memory.from_config(mem0_config)
    except Exception as e:
        logger.error(f"Failed to initialize Mem0: {e}")
        return
        
    # Wrap it with Mem0G adaptor
    filters = {
        "dataset_type": "ttl",
        "instance_idx": instance_idx
    }
    memory = Mem0G(mem0_inst, user_id=user_id, filters=filters)
    
    # Setup LLM Client
    conf = get_config()
    llm = OpenAIClient(
        api_key=conf.llm.get("api_key"),
        base_url=conf.llm.get("base_url"),
        model=conf.llm.get("model")
    )

    adaptor_results = {}
    
    def _post_process(entries: list) -> list:
        target_originals = original_questions if limit == -1 else original_questions[:limit]
        for idx, entry in enumerate(entries):
            if idx < len(target_originals) and "question" in entry:
                entry["question"] = target_originals[idx]
        return entries
    
    # 1. Single Turn (R1)
    if "all" in adaptors_to_run or "R1" in adaptors_to_run:
        logger.info("Starting R1 (Single Turn)...")
        r1 = SingleTurnAdaptor(llm=llm, memory_system=memory)
        r1_entries = run_adaptor("R1", r1, augmented_questions, limit)
        adaptor_results["R1"] = _post_process(r1_entries)

    # 2. Iterative (R2)
    if "all" in adaptors_to_run or "R2" in adaptors_to_run:
        logger.info("Starting R2 (Iterative)...")
        r2 = IterativeAdaptor(llm=llm, memory_system=memory)
        r2_entries = run_adaptor("R2", r2, augmented_questions, limit)
        adaptor_results["R2"] = _post_process(r2_entries)

    # 3. Plan & Act (R3)
    if "all" in adaptors_to_run or "R3" in adaptors_to_run:
        logger.info("Starting R3 (Plan & Act)...")
        r3 = PlanAndActAdaptor(llm=llm, memory_system=memory)
        r3_entries = run_adaptor("R3", r3, augmented_questions, limit)
        adaptor_results["R3"] = _post_process(r3_entries)

    # Compile Final Report
    final_report = {
        "dataset": "Test_Time_Learning",
        "backend": "mem0g",
        "instance_idx": instance_idx,
        "results": adaptor_results
    }
    
    # Save Results
    output_dir = Path("out/mem0g/ttl")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    filename = f"mem0g_ttl_results_{instance_idx}"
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
        
    logger.info(f"Instance {instance_idx} Finished. Results saved to {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate Adaptors on Test_Time_Learning with Mem0G (Graph)")
    
    # Selection args
    parser.add_argument("--adaptor", nargs='+', default=["all"], choices=["R1", "R2", "R3", "all"], help="Adaptors: R1, R2, R3, or all")
    parser.add_argument("--limit", type=int, default=1, help="Number of questions to run (-1 for all)")
    parser.add_argument("--instance_idx", type=str, default="0", help="Index range (e.g., '0', '0-5')")
    parser.add_argument("--output_suffix", type=str, default="", help="Suffix for output filename")
    
    # DB args
    parser.add_argument('--qdrant_host', type=str, default=None, help='Qdrant host')
    parser.add_argument('--qdrant_port', type=int, default=6333, help='Qdrant port')
    
    parser.add_argument('--memgraph_url', type=str, default=None, help='Memgraph URL')
    parser.add_argument('--memgraph_user', type=str, default=None, help='Memgraph username')
    parser.add_argument('--memgraph_pass', type=str, default=None, help='Memgraph password')
    
    args = parser.parse_args()

    indices = parse_instance_indices(args.instance_idx)
    logger.info(f"Target instances: {indices}")
    logger.info(f"Target adaptors: {args.adaptor}")

    for idx in indices:
        evaluate_one_instance(
            idx, 
            args.adaptor, 
            args.limit, 
            args.output_suffix, 
            qdrant_host=args.qdrant_host, 
            qdrant_port=args.qdrant_port, 
            memgraph_url=args.memgraph_url,
            memgraph_username=args.memgraph_user,
            memgraph_password=args.memgraph_pass
        )

if __name__ == "__main__":
    main()
