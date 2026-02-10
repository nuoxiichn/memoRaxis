
import argparse
import sys
from pathlib import Path
from mem0 import Memory
from qdrant_client import QdrantClient

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parents[3]))

from src.logger import get_logger
from src.mem0_utils import get_mem0_config
from src.benchmark_utils import parse_instance_indices, chunk_context

logger = get_logger()

def ingest_one_instance(instance_idx: int, chunk_size: int, overlap: int, qdrant_host: str = None, qdrant_port: int = 6333, force: bool = False):
    logger.info(f"=== Processing Long_Range_Understanding Instance {instance_idx} ===")
    
    # 使用预先转换好的 JSON 文件
    data_path = f"MemoryAgentBench/preview_samples/Long_Range_Understanding/instance_{instance_idx}.json"
    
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

    # 使用滑动窗口切分
    # 注意：这里我们知道它是小说文本，没有 "Document N:"，chunk_context 会自动回退到滑动窗口
    chunks = chunk_context(data["context"], chunk_size=chunk_size, overlap=overlap)

    collection_name = f"mem0_long_range_{instance_idx}"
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
            if (i + 1) % 100 == 0:
                logger.info(f"Progress: {i + 1}/{len(chunks)} chunks added")
        except Exception as e:
            logger.error(f"Failed to add chunk {i}: {e}")

    logger.info(f"Instance {instance_idx} complete: {len(chunks)} chunks ingested.")

def main():
    parser = argparse.ArgumentParser(description="Ingest Long_Range_Understanding data into Mem0")
    # 默认 Top 40 (0-39)
    parser.add_argument("--instance_idx", type=str, default="0", help="Index range (e.g., '0-39')")
    parser.add_argument("--chunk_size", type=int, default=1200, help="Chunk size for sliding window")
    parser.add_argument("--overlap", type=int, default=100, help="Overlap for sliding window")
    parser.add_argument('--qdrant_host', type=str, default=None, help='Qdrant host (e.g. localhost)')
    parser.add_argument('--qdrant_port', type=int, default=6333, help='Qdrant port')
    parser.add_argument('--force', action='store_true', help='Force re-ingestion even if data exists')
    
    args = parser.parse_args()

    indices = parse_instance_indices(args.instance_idx)
    logger.info(f"Target instances: {indices}")
    logger.info(f"Config: Chunk Size={args.chunk_size}, Overlap={args.overlap}")

    for idx in indices:
        ingest_one_instance(idx, args.chunk_size, args.overlap, args.qdrant_host, args.qdrant_port, force=args.force)

if __name__ == "__main__":
    main()
