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
    overlap: int,
    api_key: Optional[str] = None, 
    base_url: Optional[str] = None,
    force: bool = False
):
    logger.info(f"=== Processing Long_Range_Understanding Instance {instance_idx} ===")
    
    data_path = f"MemoryAgentBench/preview_samples/Long_Range_Understanding/instance_{instance_idx}.json"
    
    if not Path(data_path).exists():
        logger.error(f"Data file not found: {data_path}. Please set up data first.")
        return

    try:
        import json
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        logger.error(f"Error loading instance {instance_idx}: {e}")
        return

    # 使用滑动窗口切分
    chunks = chunk_context(data["context"], chunk_size=chunk_size, overlap=overlap)
    
    user_id = f"mirix_long_range_{instance_idx}"
    
    logger.info(f"Ingesting into MIRIX for user: {user_id}")
    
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

    if force:
        logger.info(f"Force flag set. Clearing memory for user {user_id}...")
        try:
            memory_system.reset()
            time.sleep(2) 
        except Exception as e:
            logger.error(f"Failed to clear memory: {e}")

    logger.info(f"Starting ingestion of {len(chunks)} chunks into MIRIX...")
    
    max_test_chunks = 3
    ingested_count = 0
    # Long range tasks can have many chunks, let's process them all
    for i, chunk in enumerate(chunks):
        if i >= max_test_chunks:
            logger.info(f"Test run complete after {max_test_chunks} chunks; exiting early.")
            break
        try:
            metadata = {
                "chunk_id": i,
                "instance_idx": instance_idx,
                "source": "MemoryAgentBench"
            }
            
            memory_system.add_memory(chunk, metadata=metadata)
            
            if (i + 1) % 50 == 0:
                logger.info(f"Progress: {i + 1}/{len(chunks)} chunks queued")
            ingested_count += 1
                             
        except Exception as e:
            logger.error(f"Failed to add chunk {i}: {e}")
    
    logger.info(f"Instance {instance_idx} complete: {ingested_count} chunks ingested.")


def main():
    parser = argparse.ArgumentParser(description="Ingest MemoryAgentBench Long_Range_Understanding data into MIRIX")
    parser.add_argument("--instance_idx", type=str, default="0", help="Index range (e.g., '0', '0-5', '1,3')")
    parser.add_argument("--chunk_size", type=int, default=1200, help="Chunk size for sliding window")
    parser.add_argument("--overlap", type=int, default=100, help="Overlap for sliding window")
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
            overlap=args.overlap,
            api_key=api_key, 
            base_url=base_url,
            force=args.force
        )

if __name__ == "__main__":
    main()
