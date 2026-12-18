"""Build new source-only token sidecars; never call an LLM or edit old indices."""
import argparse
import json
import os
from pathlib import Path
import pickle
import sys
import subprocess
import sqlite3
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'work/same_api_100/deps'))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--datasets',nargs='+',default=['aalcr','medqa'],choices=['aalcr','medqa'])
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--worker-id',type=int)
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    if args.workers>1 and args.worker_id is None:
        out=ROOT/'work/shared_token'
        report=json.loads((out/'index_build_report.json').read_text()) if (out/'index_build_report.json').exists() else {'passed':False,'datasets':[]}
        report['passed']=False
        for dataset in args.datasets:
            started=time.perf_counter()
            path=out/dataset/'entity_token_context.sqlite'
            with sqlite3.connect(path) as c:
                old_units=[row[0] for row in c.execute('SELECT source_id FROM units ORDER BY source_id')]
            (out/dataset/'resume_history.json').write_text(json.dumps({'initial_threads':4,'continued_workers':args.workers,'threads_per_worker':args.threads,'completed_source_ids_before_resume':old_units}))
            processes=[subprocess.Popen([sys.executable,'-u',__file__,'--datasets',dataset,'--workers',str(args.workers),'--worker-id',str(i),'--threads',str(args.threads)]) for i in range(args.workers)]
            codes=[process.wait() for process in processes]
            if any(code!=0 for code in codes):
                raise RuntimeError('Token index shard worker failed')
            config=json.loads((ROOT/'work/v4_run/full_report.json').read_text())
            record=next(x for x in config['datasets'] if x['dataset']==dataset)
            with sqlite3.connect('file:'+str(ROOT/record['context_index'])+'?mode=ro',uri=True) as old, sqlite3.connect(path) as c:
                total=old.execute('SELECT count(*) FROM pairs').fetchone()[0]
                units=old.execute('SELECT count(distinct source_id) FROM pairs').fetchone()[0]
                assert c.execute('SELECT count(*) FROM pairs').fetchone()[0]==total
                assert c.execute('SELECT count(*) FROM units').fetchone()[0]==units
                identity=json.loads(c.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()[0])
                c.execute('CREATE INDEX IF NOT EXISTS pairs_by_node ON pairs(node_id,entity,ordinal)')
                c.execute("INSERT OR REPLACE INTO metadata VALUES('complete','true')")
            result={'dataset':dataset,'passed':True,'pairs':total,'units':units,'identity':identity,'path':str(path),
                    'resumed_units':len(old_units),'workers':args.workers,'threads_per_worker':args.threads,'resume_elapsed_seconds':time.perf_counter()-started}
            path.with_suffix('.report.json').write_text(json.dumps(result,indent=2))
            report['datasets']=[x for x in report['datasets'] if x['dataset']!=dataset]+[result]
            (out/'index_build_report.json').write_text(json.dumps(report,indent=2))
        report['passed']=True
        (out/'index_build_report.json').write_text(json.dumps(report,indent=2))
        print('SHARED_TOKEN_INDEX_COMPLETE',flush=True)
        return
    sys.addaudithook(lambda event,values: (_ for _ in ()).throw(RuntimeError('No network during token index building')) if event=='socket.connect' else None)
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from rag_base.embed_model import get_embed_model
    from rag_base.shared_token_context import SharedTokenEncoder,TOKEN_CONTEXT_POLICY
    from rag_base.shared_token_index import build_shared_token_index
    torch.set_num_threads(args.threads)
    model=get_embed_model()
    encoder=SharedTokenEncoder(model)
    if args.check:
        texts=['A patient has chest pain and shortness of breath.', 'medical history ' * 500 + 'BRCA1 mutation is confirmed.']
        bundles=encoder.encode(texts)
        for text,bundle in zip(texts,bundles):
            reference=model.encode([text],normalize_embeddings=True)[0]
            assert np.allclose(bundle.global_vector,reference,atol=2e-7,rtol=2e-6)
        assert bundles[1].signature(texts[1].index('BRCA1'),len(texts[1])) >= 0
        assert bundles[1].offsets[-1,1] == len(texts[1])
        targeted=encoder.encode_query(texts[1],['BRCA1'])
        assert targeted.total_tokens>256 and targeted.segments<bundles[1].segments
        start=texts[1].index('BRCA1')
        assert targeted.signature(start,len(texts[1]))==bundles[1].signature(start,len(texts[1]))
        print(json.dumps({'passed':True,'backend':encoder.backend,'segments':[b.segments for b in bundles],'policy':TOKEN_CONTEXT_POLICY}),flush=True)
        return
    from rag_base.build_index import collect_chunks
    cfg=json.loads((ROOT/'work/v4_run/full_report.json').read_text())
    report={'passed':False,'policy':TOKEN_CONTEXT_POLICY,'index_api_calls':0,'datasets':[]}
    out=ROOT/'work/shared_token'
    out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=args.threads):
        for dataset in args.datasets:
            record=next(x for x in cfg['datasets'] if x['dataset']==dataset)
            forest_path=ROOT/'abstract_forest_cache'/('abstract_forest_'+Path(record['context_index']).parent.name+'_weighted-context-v4.pkl')
            data=pickle.loads(forest_path.read_bytes())
            source=ROOT/('extracted_data/lcr_chunks.txt' if dataset=='aalcr' else 'extracted_data/medqa_textbook/medqa_chunks.txt')
            chunks=collect_chunks(str(source))
            result=build_shared_token_index(out/dataset/'entity_token_context.sqlite',ROOT/record['context_index'],forest_path,data['abstract_forest'],chunks,encoder,
                shard_id=args.worker_id or 0,shard_count=args.workers)
            if args.worker_id is not None:
                print(json.dumps(result),flush=True)
                return
            report['datasets'].append({'dataset':dataset,**result})
            (out/'index_build_report.json').write_text(json.dumps(report,indent=2))
            del data,chunks
    report['passed']=True
    (out/'index_build_report.json').write_text(json.dumps(report,indent=2))
    print('SHARED_TOKEN_INDEX_COMPLETE',flush=True)


if __name__=='__main__':
    os.chdir(ROOT)
    main()
