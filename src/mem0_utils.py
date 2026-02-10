from typing import Optional, Dict, Any
from urllib.parse import urlparse

from .config import get_config
from .logger import get_logger

logger = get_logger()

def get_mem0_config(collection_name: str, qdrant_host: Optional[str] = None, qdrant_port: int = 6333) -> Dict[str, Any]:
    """
    Generate Mem0 configuration dictionary based on project config and optional overrides.
    
    Args:
        collection_name: Name of the Qdrant collection.
        qdrant_host: Hostname for Qdrant (overrides config if provided).
        qdrant_port: Port for Qdrant (overrides config if provided, default 6333).
        
    Returns:
        Dict containing the Mem0 configuration.
    """
    conf = get_config()
    
    # Resolve Qdrant connection details
    # Priority: Function Args (CLI) > Config.yaml > Default
    if qdrant_host is None:
        qdrant_url = conf.database.get("qdrant_url")
        if qdrant_url:
            try:
                parsed = urlparse(qdrant_url)
                qdrant_host = parsed.hostname
                if parsed.port:
                    qdrant_port = parsed.port
            except Exception as e:
                logger.warning(f"Failed to parse qdrant_url from config: {e}")
    
    qdrant_host = qdrant_host or "localhost"

    llm_provider = conf.llm.get("provider", "openai")
    embed_provider = conf.embedding.get("provider", "openai")

    mem0_config = {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": collection_name,
                "embedding_model_dims": conf.embedding.get("dim", 384), 
                "host": qdrant_host,
                "port": qdrant_port,
            }
        },
        "embedder": {
            "provider": embed_provider,
            "config": {
                "model": conf.embedding.get("model")
            },
        },
        "llm": {
            "provider": llm_provider,
            "config": {
                "model": conf.llm.get("model"),
                "api_key": conf.llm.get("api_key"),
                "max_tokens": 2000,
                "temperature": 0.1,
            }
        }
    }

    return mem0_config
