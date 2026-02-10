
import argparse
import sys
from pathlib import Path
from typing import List
from mem0 import Memory
from qdrant_client import QdrantClient

# Add project root to sys.path to allow imports
sys.path.append(str(Path(__file__).resolve().parents[3]))

from src.logger import get_logger
from src.mem0_utils import get_mem0_config
from src.benchmark_utils import parse_instance_indices

logger = get_logger()

def chunk_facts(context: str, min_chars: int = 800) -> List[str]:
    """
    Conflict Resolution 专用切分策略：
    按行读取 Fact，累积直到缓冲区字符数 > min_chars，然后作为一个 Chunk。
    """
    lines = [line.strip() for line in context.split('\n') if line.strip()]
    
    chunks = []
    current_chunk_lines = []
    current_length = 0
    
    for line in lines:
        current_chunk_lines.append(line)
        current_length += len(line)
        
        if current_length > min_chars:
            # 形成一个 chunk
            chunk_text = "\n".join(current_chunk_lines)
            chunks.append(chunk_text)
            # 重置缓冲区
            current_chunk_lines = []
            current_length = 0
            
    # 处理剩余的缓冲区
    if current_chunk_lines:
        chunk_text = "\n".join(current_chunk_lines)
        chunks.append(chunk_text)
        
    return chunks

def ingest_one_instance(instance_idx: int, min_chars: int, qdrant_host: str = None, qdrant_port: int = 6333, force: bool = False):
    logger.info(f"=== Processing Conflict_Resolution Instance {instance_idx} ===")

    data_path = f"MemoryAgentBench/preview_samples/Conflict_Resolution/instance_{instance_idx}.json"
    
    if not Path(data_path).exists():
        logger.error(f"Data file not found: {data_path}. Please run convert_all_data.py first.")
        return

    try:
        import json
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        logger.error(f"Error loading instance {instance_idx}: {e}")
        return

    # 使用专用切分策略
    chunks = chunk_facts(data["context"], min_chars=min_chars)

    collection_name = f"mem0_conflict_{instance_idx}"
    logger.info(f"Ingesting {len(chunks)} chunks into collection: {collection_name}")
    mem0_config = get_mem0_config(collection_name, qdrant_host, qdrant_port)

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
            logger.debug(f"Pre-flight check failed (likely safe to proceed): {e}")

    logger.info(f"Starting ingestion of {len(chunks)} chunks into Mem0 (Qdrant)...")
    for i, chunk in enumerate(chunks):
        try:
            metadata = {
                "chunk_id": i,
                "instance_idx": instance_idx,
                "source": "MemoryAgentBench"
            }
            memory.add(chunk, user_id=user_id, metadata=metadata, infer=False)
            if (i + 1) % 10 == 0:
                logger.info(f"Progress: {i + 1}/{len(chunks)} chunks added")
        except Exception as e:
            logger.error(f"Failed to add chunk {i}: {e}")

    logger.info(f"Instance {instance_idx} complete: {len(chunks)} chunks ingested.")

def main():
    parser = argparse.ArgumentParser(description="Ingest Conflict_Resolution data into Mem0")
    parser.add_argument("--instance_idx", type=str, default="0", help="Index range (e.g., '0-7')")
    parser.add_argument("--min_chars", type=int, default=800, help="Minimum chars per chunk")
    parser.add_argument('--qdrant_host', type=str, default=None, help='Qdrant host (e.g. localhost)')
    parser.add_argument('--qdrant_port', type=int, default=6333, help='Qdrant port')
    parser.add_argument('--force', action='store_true', help='Force re-ingestion even if data exists')
    
    args = parser.parse_args()

    indices = parse_instance_indices(args.instance_idx)
    logger.info(f"Target instances: {indices}")

    for idx in indices:
        ingest_one_instance(idx, args.min_chars, args.qdrant_host, args.qdrant_port, force=args.force)

if __name__ == "__main__":
    main()
