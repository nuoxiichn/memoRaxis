import argparse
import sys
import os
import time
import re
from pathlib import Path
from typing import Optional, List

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
from src.benchmark_utils import parse_instance_indices

logger = get_logger()

def chunk_dialogues(context: str) -> List[str]:
    """
    策略 A: 针对 Dialogue N: 格式的正则切分
    """
    parts = re.split(r'\n(Dialogue \d+:)', '\n' + context)
    chunks = []
    
    for i in range(1, len(parts), 2):
        header = parts[i].strip()
        body = parts[i+1].strip() if i+1 < len(parts) else ""
        full_text = f"{header}\n{body}"
        if len(full_text) > 10: # Filter empty
            chunks.append(full_text)
            
    return chunks

def chunk_accumulation(context: str, min_chars: int = 800) -> List[str]:
    """
    策略 B: 累积切分
    """
    lines = [line.strip() for line in context.split('\n') if line.strip()]
    chunks = []
    current_chunk_lines = []
    current_length = 0
    
    for line in lines:
        current_chunk_lines.append(line)
        current_length += len(line)
        
        if current_length > min_chars:
            chunks.append("\n".join(current_chunk_lines))
            current_chunk_lines = []
            current_length = 0
            
    if current_chunk_lines:
        chunks.append("\n".join(current_chunk_lines))
        
    return chunks

def ingest_one_instance(
    instance_idx: int, 
    api_key: Optional[str] = None, 
    base_url: Optional[str] = None,
    force: bool = False
):
    logger.info(f"=== Processing Test_Time_Learning Instance {instance_idx} ===")
    
    data_path = f"MemoryAgentBench/preview_samples/Test_Time_Learning/instance_{instance_idx}.json"
    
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

    context = data["context"]
    
    # 自适应选择策略
    if "Dialogue 1:" in context[:500]:
        logger.info("Strategy: Regex Split (Dialogue mode)")
        chunks = chunk_dialogues(context)
    else:
        logger.info("Strategy: Accumulation > 800 chars (ShortText mode)")
        chunks = chunk_accumulation(context, min_chars=800)
    
    user_id = f"mirix_ttl_{instance_idx}"
    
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
    parser = argparse.ArgumentParser(description="Ingest MemoryAgentBench Test_Time_Learning data into MIRIX")
    parser.add_argument("--instance_idx", type=str, default="0", help="Index range (e.g., '0', '0-5', '1,3')")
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
            api_key=api_key, 
            base_url=base_url,
            force=args.force
        )

if __name__ == "__main__":
    main()
