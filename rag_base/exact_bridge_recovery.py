"""Quality-preserving acceleration: compiled global + exact lazy local gates.

Token-pooled fingerprints remain an isolated experiment. This mode reuses the
verified source-only isolated-window sidecar and requires every selected seed
to satisfy that same gate. Query-identical windows reuse the global vector;
other needed windows use length-compatible batched Transformer execution.
"""
from types import SimpleNamespace

RECOVERY_VERSION = 'bridge-exact-context-batch-v1'


class ExactBridgeRecovery:
    def __init__(self, root, dataset, work, *, batch_size=4, entities_file=None):
        from benchmark.same_api_common import BridgeAdapter
        from rag_base.bridge_retrieval import get_bridge_record_cache, _forest_node_maps, _node_embedding
        from rag_base.bridge_query_fast import warm_fast_query_cache
        self.adapter = BridgeAdapter(SimpleNamespace(name=dataset, v4_work=work, entities_file=entities_file))
        self.model = self.adapter.model
        records = get_bridge_record_cache(self.adapter.db, self.adapter.table)
        _, nodes = _forest_node_maps(self.adapter.forest)
        self.packed = warm_fast_query_cache(self.adapter.forest, nodes, records, self.model, _node_embedding)
        if self.packed.context_policy is not None:
            raise RuntimeError('Exact recovery requires the original isolated-window fingerprints')
        self.encoder = self.packed.context_encoder
        self.batch_size = batch_size

    def encode_query(self, query):
        return self.encoder.encode([query])[0]

    def retrieve(self, query, vector, scope, *, source_files=None, k=3, include_abstracts=True):
        from rag_base.bridge_retrieval import retrieve_bridge_context
        from benchmark.run_shared_token_experiment import evidence
        return evidence(retrieve_bridge_context(query=query, query_embedding=vector,
            query_embedding_normalized=True, db=self.adapter.db, table_name=self.adapter.table,
            forest=self.adapter.forest, nlp=self.adapter.nlp, embed_model=self.model, k=k,
            subfolder_path=scope or None, source_files=source_files, context_batch_size=self.batch_size,
            include_abstracts=include_abstracts))

    def close(self):
        self.adapter.close()
