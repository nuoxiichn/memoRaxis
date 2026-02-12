from typing import Optional, Dict, Any
from urllib.parse import urlparse

from .config import get_config
from .logger import get_logger

logger = get_logger()

def get_mem0_config(
    collection_name: str,
    qdrant_host: Optional[str] = None,
    qdrant_port: int = 6333,
    include_graph: bool = False,
    memgraph_url: Optional[str] = None,
    memgraph_username: Optional[str] = None,
    memgraph_password: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the Mem0 configuration and optionally attach graph storage."""
    conf = get_config()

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

    config: Dict[str, Any] = {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": collection_name,
                "embedding_model_dims": conf.embedding.get("dim", 384),
                "host": qdrant_host,
                "port": qdrant_port,
            },
        },
        "embedder": {
            "provider": embed_provider,
            "config": {
                "model": conf.embedding.get("model"),
            },
        },
        "llm": {
            "provider": llm_provider,
            "config": {
                "model": conf.llm.get("model"),
                "api_key": conf.llm.get("api_key"),
                "max_tokens": 2000,
                "temperature": 0.1,
            },
        },
    }

    if include_graph:
        db_conf = conf.database
        memgraph_url = memgraph_url or db_conf.get("memgraph_url", "bolt://localhost:7687")
        memgraph_username = memgraph_username or db_conf.get("memgraph_username")
        memgraph_password = memgraph_password or db_conf.get("memgraph_password")

        config["graph_store"] = {
            "provider": "memgraph",
            "config": {
                "url": memgraph_url,
                "username": memgraph_username,
                "password": memgraph_password,
            },
            # "custom_prompt": "Please only capture people, organisations, and project links.",
        }

        # Explicit dims help when graph reasoning expects them.
        config["embedder"]["config"]["embedding_dims"] = conf.embedding.get("dim", 384)

    return config
