import argparse
import sys
import os
import time
from pathlib import Path
from typing import Optional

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
from src.mirix import Mirix
from src.mirix_utils import get_mirix_config, get_mirix_connection_info
from src.benchmark_utils import load_benchmark_data, chunk_context, parse_instance_indices

logger = get_logger()

def ingest_one_instance(
    instance_idx: int, 
    chunk_size: int, 
    api_key: Optional[str] = None, 
    base_url: Optional[str] = None,
    force: bool = False
):
    logger.info(f"=== Processing Instance {instance_idx} ===")
    
    data_path = "MemoryAgentBench/data/Accurate_Retrieval-00000-of-00001.parquet"
    try:
        data = load_benchmark_data(data_path, instance_idx)
    except Exception as e:
        logger.error(f"Error loading instance {instance_idx}: {e}")
        return

    chunks = chunk_context(data["context"], chunk_size=chunk_size)
    user_id = f"mirix_acc_ret_{instance_idx}"
    
    logger.info(f"Ingesting into MIRIX for user: {user_id}")
    
    # Initialize MIRIX Client
    try:
        client = MirixClient(api_key=api_key, base_url=base_url)

        try:
             client.initialize_meta_agent(config=get_mirix_config())
        except Exception as e:
            logger.error(f"Meta agent initialization failed: {e}")
            # It might fail if we don't have API keys in env. 
            # Assuming the environment is set up or the user will provide what's needed.
            
        memory_system = Mirix(client, user_id=user_id)
        
    except Exception as e:
        logger.error(f"Failed to initialize MIRIX: {e}")
        return

    if force:
        logger.info(f"Force flag set. Clearing memory for user {user_id}...")
        try:
            memory_system.reset()
            # Wait a bit for async clearing to propagate?
            time.sleep(2) 
        except Exception as e:
            logger.error(f"Failed to clear memory: {e}")

    logger.info(f"Starting ingestion of {len(chunks)} chunks into MIRIX...")
    
    max_test_chunks = 100
    ingested_count = 0
    for i, chunk in enumerate(chunks):
        if i >= max_test_chunks:
            logger.info(f"Test run complete after {max_test_chunks} chunks; exiting early.")
            break        
        try:
            metadata = {
                "chunk_id": i,
                "instance_idx": instance_idx
            }
            
            memory_system.add_memory(chunk, metadata=metadata)
            
            if (i + 1) % 10 == 0:
                logger.info(f"Progress: {i + 1}/{len(chunks)} chunks queued")
            ingested_count += 1
                             
        except Exception as e:
            logger.error(f"Failed to add chunk {i}: {e}")

def main():
    parser = argparse.ArgumentParser(description="Ingest MemoryAgentBench data into MIRIX")
    parser.add_argument("--instance_idx", type=str, default="0", help="Index range (e.g., '0', '0-5', '1,3')")
    parser.add_argument("--chunk_size", type=int, default=850, help="Chunk size for context splitting")
    parser.add_argument('--api_key', type=str, default=None, help='MIRIX API Key')
    parser.add_argument('--base_url', type=str, default=None, help='MIRIX Base URL')
    parser.add_argument('--force', action='store_true', help='Force re-ingestion (clears existing memory for user)')
    
    args = parser.parse_args()

    # Load connection info from config/config.yaml explicitly via utils
    mirix_conn = get_mirix_connection_info()
    
    # Determine API Key and Base URL: Args > Config
    api_key = args.api_key or mirix_conn.get("api_key")
    base_url = args.base_url or mirix_conn.get("base_url")

    indices = parse_instance_indices(args.instance_idx)
    logger.info(f"Target instances: {indices}")

    # Set env vars if provided
    if api_key:
        os.environ["MIRIX_API_KEY"] = api_key

    for idx in indices:
        ingest_one_instance(
            idx, 
            chunk_size=args.chunk_size, 
            api_key=api_key, 
            base_url=base_url,
            force=args.force
        )

if __name__ == "__main__":
    main()
