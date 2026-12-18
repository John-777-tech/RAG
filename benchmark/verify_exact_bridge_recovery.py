"""Paired, network-free complete retrieval replay on the existing 100+100."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0,str(ROOT/'work/same_api_100/deps'))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
from benchmark.run_shared_token_experiment import read, write, sha, protection
from benchmark.same_api_common import aalcr_source_files

OUT=ROOT/'work/shared_token_recovery'


def configure():
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    cfg=read(ROOT/'work/v4_run/full_report.json')
    for key,value in cfg['bridge_config'].items():
        os.environ['BRIDGE_MAX_DEPTH' if key=='max_hierarchy_depth' else 'BRIDGE_'+key.upper()] = str(int(value)) if isinstance(value,bool) else str(value)
    os.environ['BRIDGE_STRICT_PROVENANCE']='1'
    return cfg


def local(item, engine, builder, dataset, mode):
    query=item.get('prompt',item.get('question'))
    scope=f"{item['document_category']}/{item['document_set_id']}" if dataset=='aalcr' else ''
    source_files = aalcr_source_files(item) if dataset == 'aalcr' else None
    engine.batch_size=1 if mode=='legacy' else int(mode.split('_')[-1])
    start=time.perf_counter()
    vector=(engine.model.encode([query],normalize_embeddings=True)[0] if mode=='legacy' else engine.encode_query(query))
    encoded=time.perf_counter()
    e=engine.retrieve(query,vector,scope,source_files=source_files)
    searched=time.perf_counter()
    prompt,tokens=builder.build(query,e)
    finished=time.perf_counter()
    if not e.sources or any(scope and not x['source_file'].startswith(scope+'/') for x in e.sources):
        raise RuntimeError('Invalid evidence scope')
    return {'question':query,'expected_answer':item.get('answer',item.get('expected_answer')),
        'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'retrieved_sources':e.sources,
        'retrieval_diagnostics':e.diagnostics,'context_tokens':tokens,
        'retrieval_time':finished-start,'query_embedding_time':encoded-start,
        'index_search_time':searched-encoded,'context_assembly_time':finished-searched}, prompt


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--samples',type=int,default=100)
    args=parser.parse_args(); assert 1<=args.samples<=100
    sys.addaudithook(lambda event,_: (_ for _ in ()).throw(RuntimeError('Network disabled')) if event=='socket.connect' else None)
    cfg=configure()
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from benchmark.same_api_common import PromptBuilder
    from rag_base.exact_bridge_recovery import ExactBridgeRecovery, RECOVERY_VERSION
    from rag_base import bridge_query_fast as fast
    torch.set_num_threads(1)
    protected=protection()
    protected.update({str(p):sha(p) for p in (ROOT.parents[2]/'outputs/bridge-shared-token').rglob('*') if p.is_file()})
    report={'passed':False,'version':RECOVERY_VERSION,'api_calls':0,'protocol':'Paired alternating warm serial full retrieval; same loaded forest and filter; CPU/BLAS 1 thread',
        'samples_per_dataset':args.samples,'protected_sha256':protected,'datasets':[],
        'verified_source_sha256':{name:sha(ROOT/name) for name in ['rag_base/exact_bridge_recovery.py',
             'rag_base/bridge_query_fast.py','rag_base/bridge_retrieval.py','rag_base/context_encoder.py']}}
    modes=['legacy','compiled_1','compiled_2','compiled_4']
    # Load the actual pre-recovery selector for the paired timing control;
    # otherwise the new popcount implementation would speed up both arms.
    spec=importlib.util.spec_from_file_location('recovery_original_fast',OUT/'code_before/rag_base/bridge_query_fast.py')
    original=importlib.util.module_from_spec(spec);sys.modules[spec.name]=original;spec.loader.exec_module(original)
    production_select=fast.select_exact_seeds
    def old_select(*args,**kwargs):
        kwargs.pop('context_batch_size',None)
        selected,stats=original.select_exact_seeds(*args,**kwargs)
        stats.setdefault('context_encoder_calls',stats['encoded_context_texts'])
        return selected,stats
    def measured(item,engine,builder,dataset,mode):
        fast.select_exact_seeds=old_select if mode=='legacy' else production_select
        try: return local(item,engine,builder,dataset,mode)
        finally: fast.select_exact_seeds=production_select
    builder=PromptBuilder()
    for dataset in ['aalcr','medqa']:
        record=next(x for x in cfg['datasets'] if x['dataset']==dataset)
        engine=ExactBridgeRecovery(ROOT,dataset,ROOT/Path(record['context_index']).parent)
        examples=read(ROOT/f'work/same_api_100/full_{dataset}_100_manifest.json')[:args.samples]
        old={x['question']:x for x in read(ROOT/f'benchmark/results/same_api_100/{dataset}_bridge_100_same-api-100-v1.json')}
        rows=[]
        with threadpool_limits(limits=1):
            for mode in modes:
                measured(examples[0],engine,builder,dataset,mode)
            for i,item in enumerate(examples):
                pair={}
                # Rotate all positions to spread thermal and order effects.
                for mode in modes[i%len(modes):]+modes[:i%len(modes)]:
                    row,_=measured(item,engine,builder,dataset,mode); pair[mode]=row
                for mode in modes:
                    assert pair[mode]['prompt_sha256']==pair['legacy']['prompt_sha256'],(dataset,i,mode)
                    assert pair[mode]['retrieved_sources']==pair['legacy']['retrieved_sources'],(dataset,i,mode,'sources')
                rows.append(pair)
                if (i+1)%10==0:
                    print(json.dumps({'dataset':dataset,'verified':i+1,'total':len(examples)}),flush=True)
        summary={'dataset':dataset,'samples':len(rows),'same_prompt_and_sources_all_modes':len(rows),
            'legacy_matches_historical_prompt':sum(x['legacy']['prompt_sha256']==old[x['legacy']['question']]['prompt_sha256'] for x in rows),
            'modes':{mode:{'mean':statistics.mean(x[mode]['retrieval_time'] for x in rows),
                'p95':float(np.percentile([x[mode]['retrieval_time'] for x in rows],95)),
                'stages':{k:statistics.mean(x[mode][k] for x in rows) for k in ['query_embedding_time','index_search_time','context_assembly_time']},
                'mean_encoded_contexts':statistics.mean(x[mode]['retrieval_diagnostics']['query_performance']['encoded_context_texts'] for x in rows),
                'mean_context_encoder_calls':statistics.mean(x[mode]['retrieval_diagnostics']['query_performance']['context_encoder_calls'] for x in rows)} for mode in modes}}
        write(OUT/f'{dataset}_exact_verify_{args.samples}_rows.json',rows)
        report['datasets'].append(summary); write(OUT/f'exact_verify_{args.samples}_report.json',report)
        print(json.dumps(summary),flush=True)
        engine.close()
    assert all(sha(path)==digest for path,digest in protected.items())
    report.update(passed=True,protected_files_unchanged=True)
    write(OUT/f'exact_verify_{args.samples}_report.json',report)


if __name__=='__main__': main()
