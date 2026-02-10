
import argparse
import sys
import re
from pathlib import Path
from typing import List
from mem0 import Memory
from qdrant_client import QdrantClient

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parents[3]))

from src.logger import get_logger
from src.mem0_utils import get_mem0_config
from src.benchmark_utils import parse_instance_indices

logger = get_logger()

def chunk_dialogues(context: str) -> List[str]:
    """
    策略 A: 针对 Dialogue N: 格式的正则切分
    """
    # 使用正则 split，保留分隔符内容有点麻烦，不如直接 findall 或者 split 后重组
    # 这里使用 split 并重新加上 Dialogue N: 前缀
    # Split by "Dialogue \d+:\n" but keeping the delimiter is tricky in Python split.
    # We will split by newline before "Dialogue" to keep structure.
    
    parts = re.split(r'\n(Dialogue \d+:)', '\n' + context)
    chunks = []
    # parts[0] is empty or preamble
    # parts[1] is "Dialogue 1:", parts[2] is content...
    
    for i in range(1, len(parts), 2):
        header = parts[i].strip()
        body = parts[i+1].strip() if i+1 < len(parts) else ""
        full_text = f"{header}\n{body}"
        if len(full_text) > 10: # Filter empty
            chunks.append(full_text)
            
    return chunks

def chunk_accumulation(context: str, min_chars: int = 800) -> List[str]:
    """
    策略 B: 累积切分 (复用 Conflict Resolution 的逻辑)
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

def ingest_one_instance(instance_idx: int, qdrant_host: str = None, qdrant_port: int = 6333, force: bool = False):
    logger.info(f"=== Processing TTL Instance {instance_idx} ===")
    
    data_path = f"MemoryAgentBench/preview_samples/Test_Time_Learning/instance_{instance_idx}.json"
    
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

    context = data["context"]
    
    # 自适应选择策略
    if "Dialogue 1:" in context[:500]:
        logger.info("Strategy: Regex Split (Dialogue mode)")
        chunks = chunk_dialogues(context)
    else:
        logger.info("Strategy: Accumulation > 800 chars (ShortText mode)")
        chunks = chunk_accumulation(context, min_chars=800)

    collection_name = f"mem0_ttl_{instance_idx}"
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
            if (i + 1) % 50 == 0:
                logger.info(f"Progress: {i + 1}/{len(chunks)} chunks added")
        except Exception as e:
            logger.error(f"Failed to add chunk {i}: {e}")

    logger.info(f"Instance {instance_idx} complete: {len(chunks)} chunks ingested.")

def main():
    parser = argparse.ArgumentParser(description="Ingest Test_Time_Learning data into Mem0")
    parser.add_argument("--instance_idx", type=str, default="0", help="Index range (e.g., '0-5')")
    parser.add_argument('--qdrant_host', type=str, default=None, help='Qdrant host (e.g. localhost)')
    parser.add_argument('--qdrant_port', type=int, default=6333, help='Qdrant port')
    parser.add_argument('--force', action='store_true', help='Force re-ingestion even if data exists')
    args = parser.parse_args()

    indices = parse_instance_indices(args.instance_idx)
    logger.info(f"Target instances: {indices}")

    for idx in indices:
        ingest_one_instance(idx, args.qdrant_host, args.qdrant_port, force=args.force)

if __name__ == "__main__":
    main()
