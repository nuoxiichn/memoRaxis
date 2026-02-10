import argparse
import sys
import os
from pathlib import Path
from mem0 import Memory
from qdrant_client import QdrantClient
sys.path.append(str(Path(__file__).resolve().parents[3]))
from src.logger import get_logger
from src.mem0_utils import get_mem0_config
from src.benchmark_utils import load_benchmark_data, chunk_context, parse_instance_indices

logger = get_logger()

def ingest_one_instance(instance_idx: int, chunk_size: int, qdrant_host: str = None, qdrant_port: int = 6333, force: bool = False):
    logger.info(f"=== Processing Instance {instance_idx} ===")
    
    data_path = "MemoryAgentBench/data/Accurate_Retrieval-00000-of-00001.parquet"
    try:
        data = load_benchmark_data(data_path, instance_idx)
    except Exception as e:
        logger.error(f"Error loading instance {instance_idx}: {e}")
        return

    chunks = chunk_context(data["context"], chunk_size=chunk_size)

    collection_name = f"mem0_acc_ret_{instance_idx}"
    logger.info(f"Ingesting into collection: {collection_name}")
    
    mem0_config = get_mem0_config(collection_name, qdrant_host, qdrant_port)
    # Initialize Memory
    try:
        memory = Memory.from_config(mem0_config)
    except Exception as e:
        logger.error(f"Failed to initialize Mem0: {e}")
        return

    qdrant_settings = mem0_config.get("vector_store", {}).get("config", {})
    client_host = qdrant_settings.get("host") or qdrant_host or "localhost"
    client_port = qdrant_settings.get("port") or qdrant_port
    try:
        qdrant_client = QdrantClient(host=client_host, port=client_port)
    except Exception as e:
        logger.warning(f"Failed to instantiate Qdrant client ({client_host}:{client_port}): {e}")
        qdrant_client = None

    user_id = "ingest_user"

    # Check if data already exists to avoid re-ingestion
    if not force:
        try:
            existing = memory.get_all(user_id=user_id, limit=1)
            results = existing.get("results") if isinstance(existing, dict) else existing
            
            if results and len(results) > 0:
                logger.info(f"Skipping Instance {instance_idx}: Collection {collection_name} already contains data. Use --force to overwrite.")
                return
        except Exception as e:
            # Proceed if check fails (e.g. collection doesn't exist)
            logger.debug(f"Pre-flight check failed (likely safe to proceed): {e}")
    
    logger.info(f"Starting ingestion of {len(chunks)} chunks into Mem0 (Qdrant)...")
    
    # max_test_chunks = 10
    # ingested_count = 0
    for i, chunk in enumerate(chunks):
        # if i >= max_test_chunks:
        #     logger.info(f"Test run complete after {max_test_chunks} chunks; exiting early.")
        #     break
        try:
            metadata = {
                "chunk_id": i,
                "instance_idx": instance_idx,
                "source": "MemoryAgentBench"
            }
            result = memory.add(chunk, user_id=user_id, metadata=metadata, infer=False)

            # logger.debug(f"Added chunk {i}, result: {result}")
            # ingested_count += 1
            
            if (i + 1) % 10 == 0:
                logger.info(f"Progress: {i + 1}/{len(chunks)} chunks added")
        except Exception as e:
            logger.error(f"Failed to add chunk {i}: {e}")

def main():
    parser = argparse.ArgumentParser(description="Ingest MemoryAgentBench data into Mem0")
    parser.add_argument("--instance_idx", type=str, default="0", help="Index range (e.g., '0', '0-5', '1,3')")
    parser.add_argument("--chunk_size", type=int, default=850, help="Chunk size for context splitting")
    parser.add_argument('--qdrant_host', type=str, default=None, help='Qdrant host (e.g. localhost)')
    parser.add_argument('--qdrant_port', type=int, default=6333, help='Qdrant port')
    parser.add_argument('--force', action='store_true', help='Force re-ingestion even if data exists')
    
    args = parser.parse_args()

    indices = parse_instance_indices(args.instance_idx)
    logger.info(f"Target instances: {indices}")

    for idx in indices:
        ingest_one_instance(idx, args.chunk_size, args.qdrant_host, args.qdrant_port, force=args.force)

if __name__ == "__main__":
    main()
