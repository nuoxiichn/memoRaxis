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

def ingest_one_instance(
    instance_idx: int, 
    chunk_size: int, 
    qdrant_host: str = None, 
    qdrant_port: int = 6333, 
    memgraph_url: str = None,
    memgraph_username: str = None,
    memgraph_password: str = None,
    force: bool = False
):
    logger.info(f"=== Processing Instance {instance_idx} (Mem0G) ===")
    
    data_path = "MemoryAgentBench/data/Accurate_Retrieval-00000-of-00001.parquet"
    try:
        data = load_benchmark_data(data_path, instance_idx)
    except Exception as e:
        logger.error(f"Error loading instance {instance_idx}: {e}")
        return

    chunks = chunk_context(data["context"], chunk_size=chunk_size)

    collection_name = f"mem0g_acc_ret_{instance_idx}"
    logger.info(f"Ingesting into collection: {collection_name}")
    
    mem0_config = get_mem0_config(
        collection_name=collection_name, 
        qdrant_host=qdrant_host, 
        qdrant_port=qdrant_port,
        include_graph=True,
        memgraph_url=memgraph_url,
        memgraph_username=memgraph_username,
        memgraph_password=memgraph_password
    )
    
    # Initialize Memory
    try:
        memory = Memory.from_config(mem0_config)
    except Exception as e:
        logger.error(f"Failed to initialize Mem0G: {e}")
        return

    # Helper to check Qdrant (Memgraph check is implicit in Memory init usually, but we could add one)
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
            # We assume if vector store has data, graph likely has it too or we shouldn't partial ingest
            existing = memory.get_all(user_id=user_id, limit=1)
            results = existing.get("results") if isinstance(existing, dict) else existing
            
            if results and len(results) > 0:
                logger.info(f"Skipping Instance {instance_idx}: Collection {collection_name} already contains data. Use --force to overwrite.")
                return
        except Exception as e:
            # Proceed if check fails (e.g. collection doesn't exist)
            logger.debug(f"Pre-flight check failed (likely safe to proceed): {e}")
    
    logger.info(f"Starting ingestion of {len(chunks)} chunks into Mem0G (Qdrant + Memgraph)...")
    
    for i, chunk in enumerate(chunks):
        try:
            metadata = {
                "chunk_id": i,
                "instance_idx": instance_idx,
                "source": "MemoryAgentBench",
                "ingest_type": "mem0g",
                "dataset_type": "acc_ret"
            }
            # Adding to Mem0G will trigger both vector embedding and graph extraction
            memory.add(chunk, user_id=user_id, metadata=metadata, infer=False)

            if (i + 1) % 5 == 0: # Graph extraction is slower, log more frequently? Or less? 
                logger.info(f"Progress: {i + 1}/{len(chunks)} chunks added")
        except Exception as e:
            logger.error(f"Failed to add chunk {i}: {e}")

def main():
    parser = argparse.ArgumentParser(description="Ingest MemoryAgentBench data into Mem0G (with Graph)")
    parser.add_argument("--instance_idx", type=str, default="0", help="Index range (e.g., '0', '0-5', '1,3')")
    parser.add_argument("--chunk_size", type=int, default=850, help="Chunk size for context splitting")
    
    # Vector DB args
    parser.add_argument('--qdrant_host', type=str, default=None, help='Qdrant host')
    parser.add_argument('--qdrant_port', type=int, default=6333, help='Qdrant port')
    
    # Graph DB args
    parser.add_argument('--memgraph_url', type=str, default=None, help='Memgraph URL (e.g. bolt://localhost:7687)')
    parser.add_argument('--memgraph_user', type=str, default=None, help='Memgraph username')
    parser.add_argument('--memgraph_pass', type=str, default=None, help='Memgraph password')
    
    parser.add_argument('--force', action='store_true', help='Force re-ingestion even if data exists')
    
    args = parser.parse_args()

    indices = parse_instance_indices(args.instance_idx)
    logger.info(f"Target instances: {indices}")

    for idx in indices:
        ingest_one_instance(
            idx, 
            args.chunk_size, 
            qdrant_host=args.qdrant_host, 
            qdrant_port=args.qdrant_port,
            memgraph_url=args.memgraph_url,
            memgraph_username=args.memgraph_user,
            memgraph_password=args.memgraph_pass,
            force=args.force
        )

if __name__ == "__main__":
    main()
