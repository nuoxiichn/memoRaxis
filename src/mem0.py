from typing import List, Tuple, Dict, Any
from src.memory_interface import BaseMemorySystem, Evidence


class Mem0(BaseMemorySystem):
    def __init__(self, mem0_instance):
        self.mem0 = mem0_instance
        self.user_id = "ingest_user" # Match ingest user

    def retrieve(self, query: str, top_k: int = 5) -> List[Evidence]:
        """
        Adapt Mem0 search to return list of Evidence objects.
        """
        results = self.mem0.search(query, user_id=self.user_id, limit=top_k)
        
        search_hits = results.get("results") if isinstance(results, dict) else results
        
        evidences = []
        for hit in search_hits:
            # 构建 Evidence 对象
            content = hit.get("memory", "")
            metadata = {
                "score": hit.get("score", 0.0),
                "id": hit.get("id", ""),
                "source": "mem0"
            }
            # 如果 hit 中有其他元数据，也添加进去
            if "metadata" in hit and hit["metadata"] is not None:
                metadata.update(hit["metadata"])
            
            evidences.append(Evidence(content=content, metadata=metadata))
        
        return evidences

    def add_memory(self, text: str, metadata: dict = None):
        self.mem0.add(text, user_id=self.user_id, metadata=metadata)
        
    def reset(self):
        pass 