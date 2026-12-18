"""Fresh same-API recovery answers plus the 3-question routing ablation.

Existing answers can only be reused for an exactly identical full Prompt in
the routing ablation. Recovery answers are independently generated, including
questions whose historical Prompt is identical. No benchmark reference is
passed to the retriever, router, encoder or generation API.
"""
import argparse
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'work/same_api_100/deps'))
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
from benchmark.run_shared_token_experiment import read, write, sha, protection, local_query
from benchmark.verify_exact_bridge_recovery import configure, local

OUT=ROOT/'work/shared_token_recovery'


def code_identity():
    names=['benchmark/run_exact_bridge_recovery.py','benchmark/verify_exact_bridge_recovery.py',
        'rag_base/exact_bridge_recovery.py','rag_base/bridge_query_fast.py','rag_base/bridge_retrieval.py',
        'rag_base/context_encoder.py','benchmark/same_api_common.py','rag_base/shared_token_context.py',
        'rag_base/shared_token_index.py','rag_base/shared_token_bridge.py']
    return {name:sha(ROOT/name) for name in names}


def generate(examples, make_local, api, path, identity, *, reuse=None):
    identity_path=path.with_suffix('.identity.json')
    if identity_path.exists() and read(identity_path)!=identity:
        raise RuntimeError('Recovery checkpoint identity mismatch')
    write(identity_path,identity)
    key=lambda x:x.get('task_id',x.get('prompt',x.get('question')))
    completed={key(x):x for x in read(path)} if path.exists() else {}
    def work(item):
        row,prompt=make_local(item)
        query=row['question']
        if reuse and query in reuse and reuse[query]['prompt_sha256']==row['prompt_sha256']:
            row.update({k:reuse[query][k] for k in ['answer','model','usage','generation_time','generation_max_tokens'] if k in reuse[query]})
            row.update(answer_reused=True,reused_from='shared_token_v1_identical_full_prompt',api_calls_this_row=0)
        else:
            start=time.perf_counter(); response=api.answer(prompt)
            row.update(answer=response['text'],generation_time=time.perf_counter()-start,model=api.model,
                response_model=response['response_model'],usage=response['usage'],generation_max_tokens=response['max_tokens'],
                finish_reason=response['finish_reason'],answer_reused=False,api_calls_this_row=1)
        row['time']=row['retrieval_time']+row['generation_time']
        if 'task_id' in item: row['task_id']=item['task_id']
        if 'variant' in item: row['variant']=item['variant']
        return row
    for attempt in range(3):
        pending=[x for x in examples if key(x) not in completed]
        if not pending: break
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures={pool.submit(work,item):item for item in pending}
            for future in as_completed(futures):
                try:
                    row=future.result();completed[key(row)]=row
                    write(path,[completed[key(item)] for item in examples if key(item) in completed])
                    print(json.dumps({'file':path.name,'answers':len(completed),'total':len(examples)}),flush=True)
                except Exception as error:
                    print(json.dumps({'file':path.name,'retry':attempt+1,'error_type':type(error).__name__,
                                      'status':getattr(error,'status_code',None)}),flush=True)
    if len(completed)!=len(examples): raise RuntimeError('Incomplete answer experiment')
    return [completed[key(item)] for item in examples]


def run_paired_dataset(dataset,examples,work,api,builder,path,identity):
    from benchmark.same_api_common import aalcr_source_files
    """Share one loaded native filter; alternate request order by question."""
    import numpy as np
    import statistics
    from rag_base import bridge_query_fast as fast, bridge_retrieval as br
    from rag_base.shared_token_context import SharedTokenEncoder, TOKEN_CONTEXT_POLICY
    from rag_base.shared_token_index import load_shared_signatures
    from rag_base.exact_bridge_recovery import ExactBridgeRecovery
    from benchmark.run_shared_token_experiment import evidence
    engine=ExactBridgeRecovery(ROOT,dataset,work,batch_size=2)
    encoder=SharedTokenEncoder(engine.model)
    forest_path=ROOT/'abstract_forest_cache'/('abstract_forest_'+work.name+'_weighted-context-v4.pkl')
    side_identity={'encoder':encoder.identity(),'old_context_sha256':sha(work/'entity_context.sqlite'),
                   'forest_sha256':sha(forest_path),'unit_batch':16}
    signatures=load_shared_signatures(ROOT/'work/shared_token'/dataset/'entity_token_context.sqlite',side_identity)
    old=engine.packed; grouped={}
    for entity,record in old.entities.items():
        values=[signatures[int(pair)][entity] for pair in record.pair_ids]
        width=max(1,max(map(len,values)))
        sigs=np.zeros((len(values),width),dtype=np.uint64);valid=np.zeros_like(sigs,dtype=bool)
        for i,row in enumerate(values):
            sigs[i,:len(row)]=row;valid[i,:len(row)]=True
        grouped[entity]=replace(record,signatures=sigs,valid=valid)
    token_packed=replace(old,entities=grouped,context_policy=TOKEN_CONTEXT_POLICY,context_encoder=None)
    cache_key=(id(old.forest),id(old.records),id(old.model))
    def token_local(item):
        query=item.get('prompt',item.get('question'))
        scope=f"{item['document_category']}/{item['document_set_id']}" if dataset=='aalcr' else ''
        source_files = aalcr_source_files(item) if dataset == 'aalcr' else None
        fast._CACHE[cache_key]=token_packed
        started=time.perf_counter()
        bundle=encoder.encode_query(query,br._recognize_entities(query,engine.adapter.nlp))
        embedded=time.perf_counter()
        result=br.retrieve_bridge_context(query=query,query_embedding=bundle.global_vector,query_embedding_normalized=True,
            db=engine.adapter.db,table_name=engine.adapter.table,forest=engine.adapter.forest,nlp=engine.adapter.nlp,
            embed_model=engine.model,k=3,subfolder_path=scope or None,source_files=source_files,
            shared_context=bundle,shared_routing=None)
        e=evidence(result);searched=time.perf_counter();prompt,tokens=builder.build(query,e);ended=time.perf_counter()
        return {'question':query,'expected_answer':item.get('answer',item.get('expected_answer')),
            'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'retrieved_sources':e.sources,
            'retrieval_diagnostics':e.diagnostics,'context_tokens':tokens,'retrieval_time':ended-started,
            'query_embedding_time':embedded-started,'index_search_time':searched-embedded,'context_assembly_time':ended-searched},prompt
    prepared={};replays={'exact':[],'token_no_route':[]};tasks=[]
    try:
        for variant in ['exact','token_no_route']:
            if variant=='exact': fast._CACHE[cache_key]=old
            (local(examples[0],engine,builder,dataset,'compiled_2') if variant=='exact' else token_local(examples[0]))
        # Alternate retrieval order as well as API dispatch order. Every timer
        # includes the full encode/search/Prompt path and no answer generation.
        for i,item in enumerate(examples):
            query=item.get('prompt',item.get('question'))
            for variant in (['exact','token_no_route'] if i%2==0 else ['token_no_route','exact']):
                if variant=='exact':
                    fast._CACHE[cache_key]=old
                    row,prompt=local(item,engine,builder,dataset,'compiled_2')
                else: row,prompt=token_local(item)
                task_id=f'{variant}:{i}'
                prepared[task_id]=(row,prompt);replays[variant].append(row)
                tasks.append(dict(item,variant=variant,task_id=task_id))
        # A second complete replay certifies Prompt/source stability before the
        # index is closed; this validation is not included in timing means.
        for task in tasks:
            if task['variant']=='exact':
                fast._CACHE[cache_key]=old
                row,_=local(task,engine,builder,dataset,'compiled_2')
            else: row,_=token_local(task)
            expected=prepared[task['task_id']][0]
            assert row['prompt_sha256']==expected['prompt_sha256']
            assert row['retrieved_sources']==expected['retrieved_sources']
    finally:
        fast._CACHE[cache_key]=old;engine.close()
    # Index/model work is finished before any requests. The two algorithms'
    # requests are interleaved in a single eight-worker executor.
    rows=generate(tasks,lambda item:prepared[item['task_id']],api,path,identity)
    result=[]
    from benchmark.evaluate_all_methods import evaluate_single_file
    old_answers={x['question']:x for x in read(ROOT/f'benchmark/results/same_api_100/{dataset}_bridge_100_same-api-100-v1.json')}
    for variant in ['exact','token_no_route']:
        subset=[x for x in rows if x['variant']==variant]
        variant_path=path.with_name(path.stem+'_'+variant+'.json');write(variant_path,subset)
        write(variant_path.with_suffix('.serial.json'),replays[variant])
        metrics=evaluate_single_file(str(variant_path),variant,skip_bertscore=identity['stage']=='smoke')
        result.append({'dataset':dataset,'variant':variant,'samples':len(subset),'prediction_file':str(variant_path),
            'metrics':metrics,'fresh_answers':len(subset),'reused_identical_prompts':0,
            'serial_mean':statistics.mean(x['retrieval_time'] for x in replays[variant]),
            'serial_p95':float(np.percentile([x['retrieval_time'] for x in replays[variant]],95)),
            'historical_prompt_matches':sum(x['prompt_sha256']==old_answers[x['question']]['prompt_sha256'] for x in subset),
            'live_serial_prompt_matches':len(subset)})
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['smoke','full','routing'],required=True)
    args=parser.parse_args()
    config=configure()
    import torch
    from threadpoolctl import threadpool_limits
    from benchmark.same_api_common import SharedAPI, BudgetedPromptBuilder, get_model
    from benchmark.evaluate_all_methods import evaluate_single_file
    from rag_base.exact_bridge_recovery import ExactBridgeRecovery, RECOVERY_VERSION
    torch.set_num_threads(1)
    api=SharedAPI();assert api.model=='deepseek-v4.1-flash'
    builder=BudgetedPromptBuilder();code=code_identity();revision=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()[:10]
    protected=protection()
    protected.update({str(p):sha(p) for p in (ROOT.parents[2]/'outputs/bridge-shared-token').rglob('*') if p.is_file()})
    if args.stage=='full':
        gate=read(OUT/'smoke_report.json')
        assert gate['passed'] and gate['source_sha256']==code,'Current-code API smoke required'
        verification=read(OUT/'exact_verify_100_report.json')
        assert verification['passed'],'Passing 200-query exact replay required'
        assert all(code[name]==digest for name,digest in verification['verified_source_sha256'].items()),'Replay used stale code'
    report={'passed':False,'stage':args.stage,'version':RECOVERY_VERSION,'source_sha256':code,
        'started_at':datetime.now(timezone.utc).isoformat(),'model':api.model,'datasets':[]}
    write(ROOT.parents[2]/'work/ACTIVE_SHARED_TOKEN_RECOVERY_RUN.json',{'stage':args.stage,'pid':os.getpid()})
    for dataset in ['aalcr','medqa']:
        record=next(x for x in config['datasets'] if x['dataset']==dataset)
        examples=read(ROOT/f'work/same_api_100/full_{dataset}_100_manifest.json')
        if args.stage=='smoke': examples=[examples[i] for i in [0,49,99]]
        identity={'source_sha256':code,'model':api.model,'questions':[x.get('prompt',x.get('question')) for x in examples],
                  'batch_size':2,'top_k':3,'context_cap':8000,'temperature':0,'stage':args.stage}
        path=OUT/f'{dataset}_{args.stage}_{revision}_answers.json'
        with threadpool_limits(limits=1):
            if args.stage in ['smoke','full']:
                paired=run_paired_dataset(dataset,examples,ROOT/Path(record['context_index']).parent,api,builder,path,identity)
                report['datasets'].extend(paired)
                write(OUT/f'{args.stage}_report.json',report)
                continue
            if args.stage=='routing':
                from rag_base.shared_token_bridge import SharedTokenBridge
                engine=SharedTokenBridge(ROOT,dataset,ROOT/Path(record['context_index']).parent,get_model())
                control=next(x for x in read(OUT/'full_report.json')['datasets'] if x['dataset']==dataset and x['variant']=='token_no_route')
                reuse={x['question']:x for x in read(control['prediction_file'])}
                make_local=lambda item:local_query(item,engine,builder,dataset)
            else:
                engine=ExactBridgeRecovery(ROOT,dataset,ROOT/Path(record['context_index']).parent,batch_size=2)
                reuse=None
                make_local=lambda item:local(item,engine,builder,dataset,'compiled_2')
            try:
                rows=generate(examples,make_local,api,path,identity,reuse=reuse)
                # Revalidation after live generation; generation time is not
                # used as formal serial retrieval latency.
                replay=[]
                for item,answer in zip(examples,rows):
                    row,_=make_local(item)
                    assert row['prompt_sha256']==answer['prompt_sha256']
                    replay.append(row)
                write(path.with_suffix('.serial.json'),replay)
            finally: engine.close()
            metrics=evaluate_single_file(str(path),'Shared tokens with routing',
                                         skip_bertscore=args.stage=='smoke')
        report['datasets'].append({'dataset':dataset,'samples':len(rows),'prediction_file':str(path),
            'metrics':metrics,'fresh_answers':sum(not x['answer_reused'] for x in rows),
            'reused_identical_prompts':sum(x['answer_reused'] for x in rows),'live_serial_prompt_matches':len(replay)})
        write(OUT/f'{args.stage}_report.json',report)
    assert all(sha(path)==digest for path,digest in protected.items()),'Historical/baseline file changed'
    assert code_identity()==code,'Source code changed during answer experiment'
    report.update(passed=True,protected_files_unchanged=True,finished_at=datetime.now(timezone.utc).isoformat())
    write(OUT/f'{args.stage}_report.json',report)
    write(ROOT.parents[2]/'work/ACTIVE_SHARED_TOKEN_RECOVERY_RUN.json',{'stage':args.stage+'_complete','pid':None,'report':str(OUT/f'{args.stage}_report.json')})
    print(json.dumps({'passed':True,'stage':args.stage}),flush=True)


if __name__=='__main__': main()
