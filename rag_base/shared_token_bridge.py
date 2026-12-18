"""API-independent shared-token Bridge pipeline over versioned side indices."""
import json
import os
from pathlib import Path
import pickle

from rag_base.shared_token_context import SharedTokenEncoder,TOKEN_CONTEXT_POLICY,ROUTING
from rag_base.shared_token_index import file_hash,load_shared_signatures
from rag_base.bridge_enhancements import BridgeConfig


class SharedTokenBridge:
    def __init__(self, root, dataset, work, model):
        from lab_1806_vec_db import VecDB
        from entity.ruler import enhance_spacy
        from rag_base.bridge_retrieval import get_bridge_record_cache,warm_bridge_forest
        from trag_tree.set_cuckoo_abstract_addresses import update_cuckoo_filter_with_abstract_addresses
        root,work=Path(root),Path(work)
        cfg=BridgeConfig.from_env()
        if not cfg.adaptive_traversal or not cfg.contextual_fingerprints or cfg.semantic_min_keep:
            raise ValueError('Shared-token v1 requires contextual adaptive retrieval with semantic_min_keep=0')
        self.model,self.encoder=model,SharedTokenEncoder(model)
        forest_path=root/'abstract_forest_cache'/('abstract_forest_'+work.name+'_weighted-context-v4.pkl')
        data=pickle.loads(forest_path.read_bytes())
        self.forest=data['abstract_forest']
        self.db=VecDB(str(root/'vec_db_cache'/(work.name+'.db')))
        self.table=self.db.get_all_keys()[0]
        entities=root/('extracted_data/aalcr_entities_list.txt' if dataset=='aalcr' else 'extracted_data/medqa_textbook_entities_list.txt')
        self.nlp=enhance_spacy(entities.read_text().splitlines(),language='en')
        os.environ['BRIDGE_CONTEXT_INDEX_PATH']=str(work/'entity_context.sqlite')
        self.records=get_bridge_record_cache(self.db,self.table)
        warm_bridge_forest(self.forest,self.records,model,prepare_fast_cache=False)
        path=root/'work/shared_token'/dataset/'entity_token_context.sqlite'
        self.index_identity={'encoder':self.encoder.identity(),'old_context_sha256':file_hash(work/'entity_context.sqlite'),
                             'forest_sha256':file_hash(forest_path),'unit_batch':16}
        signatures=load_shared_signatures(path,self.index_identity)
        nodes={n.get_pair_id():n for t in self.forest for n in t.get_all_nodes().values()}
        if set(signatures)-set(nodes):
            raise RuntimeError('Token sidecar references an unknown abstract')
        for node in nodes.values():
            current=signatures.get(node.get_pair_id(),{})
            if set(current)!=set(node.entity_scores):
                raise RuntimeError('Token sidecar did not preserve all weighted entity links')
            node.entity_context_signatures=current
            node.context_signature_policy=TOKEN_CONTEXT_POLICY
        from rag_base.bridge_query_fast import warm_fast_query_cache
        self.packed=warm_fast_query_cache(self.forest,list(nodes.values()),self.records,model,
            __import__('rag_base.bridge_retrieval',fromlist=['_node_embedding'])._node_embedding)
        update_cuckoo_filter_with_abstract_addresses(data['entity_abstract_address_map'])
        self.routing=dict(ROUTING)

    def retrieve(self, question, bundle, scope=None):
        from rag_base.bridge_retrieval import retrieve_bridge_context
        return retrieve_bridge_context(query=question,query_embedding=bundle.global_vector,
            query_embedding_normalized=True,db=self.db,table_name=self.table,forest=self.forest,nlp=self.nlp,
            embed_model=self.model,k=3,subfolder_path=scope or None,shared_context=bundle,shared_routing=self.routing)

    def encode_query(self, question):
        from rag_base.bridge_retrieval import _recognize_entities
        return self.encoder.encode_query(question,_recognize_entities(question,self.nlp))

    def close(self):
        from rag_base.bridge_retrieval import clear_bridge_retrieval_caches
        clear_bridge_retrieval_caches()
