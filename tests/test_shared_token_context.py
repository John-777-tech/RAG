import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from rag_base.shared_token_context import EncodedText,assemble_text,TOKEN_CONTEXT_POLICY
from rag_base.shared_token_index import build_shared_token_index,load_shared_signatures


def test_overflow_token_dedup_prefers_central_piece_and_preserves_late_tokens():
    first=np.asarray([[0.,0.],[1.,0.],[1.,0.],[1.,0.],[0.,0.]],dtype=np.float32)
    second=np.asarray([[0.,0.],[-1.,0.],[-1.,0.],[-1.,0.],[0.,0.]],dtype=np.float32)
    bundle=assemble_text('aa bb cc dd',[(0,[(0,0),(0,2),(3,5),(6,8),(0,0)],first),
                                     (1,[(0,0),(3,5),(6,8),(9,11),(0,0)],second)],np.ones(2),1)
    assert bundle.offsets.tolist()==[[0,2],[3,5],[6,8],[9,11]]
    assert bundle.token_vectors[1].tolist()==[1.,0.]  # nearer center of earlier segment
    assert bundle.token_vectors[2].tolist()==[-1.,0.]
    assert bundle.signature(0,2)!=bundle.signature(6,8)
    assert bundle.signature(9,11)>=0
    with pytest.raises(RuntimeError,match='No encoded tokens'):
        bundle.signature(30,40)


def test_pool_cache_is_position_based_even_when_context_text_repeats():
    bundle=EncodedText('bank bank',None,np.asarray([[0,4],[5,9]]),np.asarray([[1.,0.],[-1.,0.]],dtype=np.float32),1,1)
    assert bundle.signature(0,4)!=bundle.signature(5,9)
    assert len(bundle.signature_cache)==2


def test_sidecar_covers_old_links_reuses_complete_index_and_rejects_mismatch(tmp_path):
    old=tmp_path/'old.sqlite'
    with sqlite3.connect(old) as c:
        c.executescript('CREATE TABLE metadata(key TEXT,value TEXT); CREATE TABLE contexts(hash TEXT PRIMARY KEY,text TEXT); CREATE TABLE pairs(entity TEXT,node_id INTEGER,ordinal INTEGER,source_id TEXT,start INTEGER,end INTEGER,importance REAL,context_hash TEXT);')
        c.execute("INSERT INTO metadata VALUES('complete','true')")
        c.executemany('INSERT INTO contexts VALUES(?,?)',[('a','apple'),('b','fruit')])
        c.executemany('INSERT INTO pairs VALUES(?,?,?,?,?,?,?,?)',[('apple',-9,0,'A-9',0,5,.8,'a'),('fruit',-9,0,'C0',0,5,.7,'b')])
    forest_path=tmp_path/'forest.pkl'
    forest_path.write_bytes(b'unchanged forest')
    node=SimpleNamespace(get_pair_id=lambda:-9,get_content=lambda:'apple')
    forest=[SimpleNamespace(get_all_nodes=lambda:{-9:node})]
    class Encoder:
        calls=0
        def identity(self):
            return {'policy':TOKEN_CONTEXT_POLICY}
        def encode(self,texts,required_ranges=None):
            self.calls+=1
            return [EncodedText(t,None,np.asarray([[0,len(t)]]),np.asarray([[1.,0.]],dtype=np.float32),1,1) for t in texts]
    encoder=Encoder()
    path=tmp_path/'new.sqlite'
    report=build_shared_token_index(path,old,forest_path,forest,['fruit'],encoder,unit_batch=2)
    assert report['pairs']==2 and report['units']==2
    assert set(load_shared_signatures(path,report['identity'])[-9])=={'apple','fruit'}
    assert build_shared_token_index(path,old,forest_path,forest,['fruit'],encoder,unit_batch=2)['reused']
    assert encoder.calls==1
    with pytest.raises(RuntimeError,match='incompatible'):
        load_shared_signatures(path,{'encoder':{'policy':'old'}})
    assert old.read_bytes()!=path.read_bytes()
    shard_path=tmp_path/'sharded.sqlite'
    for shard in range(2):
        partial=build_shared_token_index(shard_path,old,forest_path,forest,['fruit'],encoder,unit_batch=2,shard_id=shard,shard_count=2)
        assert partial['passed']
    with sqlite3.connect(shard_path) as c:
        assert c.execute('SELECT count(*) FROM units').fetchone()[0]==2
        assert c.execute('SELECT count(*) FROM pairs').fetchone()[0]==2
        assert c.execute("SELECT value FROM metadata WHERE key='complete'").fetchone()[0]=='false'
        c.execute("UPDATE metadata SET value='true' WHERE key='complete'")
    assert load_shared_signatures(shard_path,report['identity'])==load_shared_signatures(path,report['identity'])


def test_shared_query_routes_light_or_refine_and_rejects_old_fingerprints():
    from rag_base import bridge_retrieval as br
    from rag_base.bridge_query_fast import warm_fast_query_cache,select_exact_seeds
    from rag_base.bridge_enhancements import BridgeConfig,classify_query_traversal
    from rag_base.shared_token_context import ROUTING
    from trag_tree.abstract_node import AbstractNode
    br.clear_bridge_retrieval_caches()
    query='What is apple?'
    bundle=EncodedText(query,np.asarray([1.,0.]),np.asarray([[0,len(query)]]),np.asarray([[1.,0.]],dtype=np.float32),1,1)
    nodes=[AbstractNode(0,'apple',[0,1]),AbstractNode(1,'apple',[2,3])]
    for node in nodes:
        node.add_entity('apple',score=1.)
        node.entity_context_signatures={'apple':(bundle.signature(0,len(query)),)}
        node.context_signature_policy=TOKEN_CONTEXT_POLICY
    records=br.BridgeRecordCache(abstracts={0:{'embedding':[1.,0.]},1:{'embedding':[0.,1.]}})
    forest=[SimpleNamespace()];model=SimpleNamespace()
    packed=warm_fast_query_cache(forest,nodes,records,model,br._node_embedding)
    args=(query,bundle.global_vector,True,['apple'],[('apple',[0,1])],packed,model,BridgeConfig(initial_abstract_k=2))
    plan=classify_query_traversal(query,3)
    selected,stats=select_exact_seeds(*args,shared_context=bundle,routing=ROUTING,query_plan=plan)
    assert [n.pair_id for n in selected]==[0,1] and stats['route']=='lightweight'
    selected,stats=select_exact_seeds(*args,shared_context=bundle,routing={**ROUTING,'enabled':False},query_plan=plan)
    assert len(selected)==2 and stats['route']=='refine' and stats['encoded_context_texts']==0
    bundle.total_tokens=1000
    _,stats=select_exact_seeds(*args,shared_context=bundle,routing=ROUTING,query_plan=plan)
    assert stats['route']=='refine'  # Sparse selected segments cannot hide full Query length.
    assert packed.context_encoder is None
    packed.context_policy=None
    with pytest.raises(RuntimeError,match='policy'):
        select_exact_seeds(*args,shared_context=bundle)
    br.clear_bridge_retrieval_caches()


def test_retrieval_reuses_recognized_entities_and_never_calls_context_encoder():
    from rag_base import bridge_retrieval as br
    from rag_base.bridge_enhancements import BridgeConfig
    from trag_tree.abstract_node import AbstractNode
    br.clear_bridge_retrieval_caches()
    query='What is apple?'
    bundle=EncodedText(query,np.asarray([1.,0.]),np.asarray([[0,len(query)]]),np.asarray([[1.,0.]],dtype=np.float32),1,1)
    bundle.recognized_entities=('apple',)
    node=AbstractNode(0,'apple evidence',[0],metadata={'source_file':'book.txt'})
    node.add_entity('apple',score=1.)
    node.entity_context_signatures={'apple':(bundle.signature(0,len(query)),)}
    node.context_signature_policy=TOKEN_CONTEXT_POLICY
    rows=[([1.,0.],{'type':'tree_node','pair_id':'0'}),([1.,0.],{'type':'raw_chunk','chunk_id':'0','content':'apple evidence','source_file':'book.txt'})]
    model=SimpleNamespace(encode=lambda *a,**kw:pytest.fail('Unexpected extra encoder call'))
    nlp=lambda text:pytest.fail('Recognized entities were not reused')
    result=br.retrieve_bridge_context(query=query,query_embedding=bundle.global_vector,query_embedding_normalized=True,
        db=SimpleNamespace(extract_data=lambda table:iter(rows)),table_name='shared',
        forest=[SimpleNamespace(get_all_nodes=lambda:{0:node})],nlp=nlp,embed_model=model,k=1,
        config=BridgeConfig(max_hierarchy_depth=0),lookup_pair_ids=lambda entity:[0],shared_context=bundle)
    assert result.chunks[0]['chunk_id']=='0' and result.entities==['apple']
    assert br.get_query_diagnostics()['query_performance']['encoded_context_texts']==0
    br.clear_bridge_retrieval_caches()
