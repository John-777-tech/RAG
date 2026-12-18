"""
AbstractNode类：代表Forest中的摘要节点

新的架构中，Forest存储的是Abstract（摘要）而不是Entity（实体）
"""
from typing import Dict, List, Optional


class AbstractNode:
    """摘要节点，存储在Forest中"""
    
    def __init__(
        self,
        pair_id: int,
        content: str,
        chunk_ids: List[int],
        *,
        level: int = 0,
        is_internal: bool = False,
        metadata: Optional[dict] = None,
    ):
        """
        Args:
            pair_id: 摘要节点ID；叶节点ID对应向量库中的pair_id
            content: 摘要内容
            chunk_ids: 此节点覆盖的原始chunk IDs
            level: 0表示叶摘要，数值越大表示抽象层级越高
            is_internal: 是否为递归汇总得到的内部摘要节点
            metadata: 文件来源等辅助信息
        """
        self.pair_id = pair_id
        self.content = content
        self.chunk_ids = list(dict.fromkeys(chunk_ids))
        self.level = level
        self.is_internal = is_internal
        self.meta = dict(metadata or {})
        
        # 层次关系（父子关系）
        self.parent: Optional['AbstractNode'] = None
        self.children: List['AbstractNode'] = []
        
        # 用于存储指向该abstract的entities（反向索引）
        self.entities: List[str] = []
        self.entity_scores: Dict[str, float] = {}
        self.entity_context_signatures: Dict[str, tuple] = {}
    
    def add_children(self, node: 'AbstractNode'):
        """添加子节点"""
        if node is self:
            raise ValueError("an abstract node cannot be its own child")
        if node in self.children:
            return
        node.parent = self
        self.children.append(node)
    
    def get_children(self) -> List['AbstractNode']:
        """获取子节点列表"""
        return self.children
    
    def get_parent(self) -> Optional['AbstractNode']:
        """获取父节点"""
        return self.parent
    
    def get_ancestors(self, max_depth: Optional[int] = None) -> List['AbstractNode']:
        """获取祖先节点；max_depth=None时保留旧版的全量行为。"""
        ancestors = []
        ancestor = self.parent
        while ancestor is not None and (max_depth is None or len(ancestors) < max_depth):
            ancestors.append(ancestor)
            ancestor = ancestor.parent
        return ancestors
    
    def get_all_descendants(self, max_depth: Optional[int] = None) -> List['AbstractNode']:
        """获取后代节点；max_depth用于实现论文中有界的深度d。"""
        if max_depth is not None and max_depth <= 0:
            return []
        descendants = []
        for child in self.children:
            descendants.append(child)
            next_depth = None if max_depth is None else max_depth - 1
            descendants.extend(child.get_all_descendants(next_depth))
        return descendants
    
    def get_context(self) -> str:
        """获取层次关系上下文"""
        ancestors = self.get_ancestors()
        ancestor_length = len(ancestors)
        context = ""
        
        if ancestor_length > 0:
            ancestor_length = min(3, ancestor_length)
            ancestor_texts = [f"Abstract{p.pair_id}" for p in ancestors[-ancestor_length:]]
            context += f"在摘要层次结构中，Abstract{self.pair_id}的向上层级关系有：{', '.join(ancestor_texts)}"
        
        children = self.get_children()
        children_length = len(children)
        if children_length > 0:
            if ancestor_length > 0:
                context += "；"
            child_texts = [f"Abstract{c.pair_id}" for c in children[:3]]
            context += f"Abstract{self.pair_id}的向下子节点有：{', '.join(child_texts)}"
        
        context += "。"
        return context
    
    def add_entity(self, entity: str, score: float = 1.0):
        """添加实体及其在该摘要中的重要性分数。"""
        if entity not in self.entities:
            self.entities.append(entity)
        self.entity_scores[entity] = max(
            float(score), self.entity_scores.get(entity, 0.0)
        )
    
    def get_entities(self) -> List[str]:
        """获取包含该abstract的所有entities"""
        return self.entities

    def get_entity_score(self, entity: str, default: float = 1.0) -> float:
        """返回实体关联权重；旧缓存没有分数时保持向后兼容。"""
        scores = getattr(self, "entity_scores", {})
        return float(scores.get(entity, default))

    def get_level(self) -> int:
        return int(getattr(self, "level", 0))

    def is_leaf(self) -> bool:
        return not self.get_children()
    
    def get_pair_id(self) -> int:
        """获取pair_id"""
        return self.pair_id
    
    def get_content(self) -> str:
        """获取摘要内容"""
        return self.content
    
    def get_chunk_ids(self) -> List[int]:
        """获取对应的chunk IDs"""
        return self.chunk_ids

