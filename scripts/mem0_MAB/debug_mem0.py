#!/usr/bin/env python3
"""
独立的Mem0调试脚本 - 用于排查数据未存储到Qdrant的问题
"""
from mem0 import Memory
import logging
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[3]))
from src.mem0_utils import get_mem0_config
# 设置日志
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_mem0_basic():
    """测试mem0的基本功能"""
    
    collection_name = "test_debug_collection"
    qdrant_host = "localhost"
    qdrant_port = 6333
    
    print("="*60)
    print("步骤 1: 配置 Mem0")
    print("="*60)
    
    mem0_config = get_mem0_config(collection_name, qdrant_host, qdrant_port)
    
    print(f"配置: {mem0_config}")
    
    print("\n" + "="*60)
    print("步骤 2: 初始化 Memory")
    print("="*60)
    
    try:
        memory = Memory.from_config(mem0_config)
        print("✓ Memory 初始化成功")
    except Exception as e:
        print(f"✗ Memory 初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    user_id = "test_user"
    
    print("\n" + "="*60)
    print("步骤 3: 检查现有数据")
    print("="*60)
    
    try:
        existing = memory.get_all(user_id=user_id)
        print(f"现有数据: {existing}")
        print(f"数据类型: {type(existing)}")
    except Exception as e:
        print(f"✗ 获取现有数据失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("步骤 4: 添加测试数据")
    print("="*60)
    
    test_messages = [
        "Alice is my best friend",
        "Bob likes to play basketball",
        "Charlie works as a software engineer"
    ]
    
    for msg in test_messages:
        print(f"\n添加消息: {msg}")
        try:
            result = memory.add(msg, user_id=user_id)
            print(f"✓ 添加结果: {result}")
            print(f"  结果类型: {type(result)}")
        except Exception as e:
            print(f"✗ 添加失败: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*60)
    print("步骤 5: 再次检查所有数据")
    print("="*60)
    
    try:
        all_memories = memory.get_all(user_id=user_id)
        print(f"所有记忆: {all_memories}")
        print(f"数据类型: {type(all_memories)}")
        
        if isinstance(all_memories, dict):
            results = all_memories.get("results", [])
        elif isinstance(all_memories, list):
            results = all_memories
        else:
            results = []
        
        print(f"\n✓ 找到 {len(results)} 条记忆")
        
        for i, mem in enumerate(results):
            print(f"\n记忆 {i+1}:")
            print(f"  {mem}")
            
    except Exception as e:
        print(f"✗ 获取所有数据失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("步骤 6: 测试搜索功能")
    print("="*60)
    
    try:
        search_result = memory.search("Alice", user_id=user_id, limit=5)
        print(f"搜索 'Alice' 的结果: {search_result}")
        print(f"结果类型: {type(search_result)}")
    except Exception as e:
        print(f"✗ 搜索失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("步骤 7: 直接检查 Qdrant")
    print("="*60)
    
    try:
        from qdrant_client import QdrantClient
        
        client = QdrantClient(host=qdrant_host, port=qdrant_port)
        
        # 检查collection是否存在
        collections = client.get_collections()
        print(f"所有collections: {[c.name for c in collections.collections]}")
        
        if collection_name in [c.name for c in collections.collections]:
            print(f"✓ Collection '{collection_name}' 存在")
            
            # 获取collection信息
            collection_info = client.get_collection(collection_name)
            print(f"Collection 信息:")
            print(f"  向量数量: {collection_info.points_count}")
            print(f"  向量维度: {collection_info.config.params.vectors}")
            
            # 尝试获取一些点
            if collection_info.points_count > 0:
                points = client.scroll(
                    collection_name=collection_name,
                    limit=5,
                    with_payload=True,
                    with_vectors=False
                )
                print(f"\n前几个点:")
                for point in points[0]:
                    print(f"  ID: {point.id}")
                    print(f"  Payload: {point.payload}")
            else:
                print("  ⚠ Collection 中没有点!")
        else:
            print(f"✗ Collection '{collection_name}' 不存在")
            
    except Exception as e:
        print(f"✗ 检查 Qdrant 失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("调试完成")
    print("="*60)

if __name__ == "__main__":
    test_mem0_basic()
