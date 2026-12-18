"""Run the v9 switches through CoherentBridge.retrieve, including frozen-pool replay."""
from rag_base.bridge_child_relation import ChildRelationBridge
from rag_base.bridge_evidence_groups import CoherentBridge


class RelationEvidenceRetriever(ChildRelationBridge):
    def __init__(self, corpus, engine, encoding, config, *, use_relation=True, use_operation=True):
        super().__init__(corpus, engine, encoding, config)
        self.use_relation = use_relation
        self.use_operation = use_operation

    def select_context(self, query, encoded, pool, *, examples=False):
        ranked = self.rank_with_parents(encoded, pool)
        result = self.operation(query, ranked, examples) if self.use_operation else None
        if result is None and self.use_relation:
            result = self.relation(query, encoded, ranked, examples)
        if result is None:
            return CoherentBridge.select_context(self, query, encoded, ranked, examples=examples)
        context, tokens, origins = result
        return context, tokens, [cid for cid, _, _ in origins]
