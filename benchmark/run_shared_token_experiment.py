"""New shared-token algorithm: endpoint, real-API smoke, then paired 100-Q runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import asdict
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parents[2]
RUN=ROOT/'work/shared_token'
OUT=PROJECT/'outputs/bridge-shared-token'
RESULTS=ROOT/'benchmark/results/shared_token'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'work/same_api_100/deps'))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));temp.replace(path)


def source_hashes():
    return {str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),*[ROOT/'rag_base'/name for name in
        ['shared_token_context.py','shared_token_index.py','shared_token_bridge.py','bridge_query_fast.py','bridge_retrieval.py']],ROOT/'benchmark/same_api_common.py']}


def protection():
    expected=read(ROOT/'work/same_api_100/protected_previous_hashes.json')
    for dataset in read(ROOT/'work/v4_full_retrieval/report.json')['datasets']:
        expected.update(dataset['index_hashes_unchanged'])
    for folder in ['same-api-100','bridge-cache-fix','bridge-fast-query','bridge-rag-updated-comparison']:
        expected.update({str(p):sha(p) for p in (PROJECT/'outputs'/folder).rglob('*') if p.is_file()})
    assert all(sha(path)==digest for path,digest in expected.items())
    return expected


def evidence(result):
    from benchmark.same_api_common import Evidence
    from rag_base.bridge_retrieval import get_query_diagnostics
    e=Evidence()
    e.sections['Global Background']=result.global_abstracts
    e.sections['Logical Relations and Abstracts']=result.relational_abstracts
    for row in result.chunks:
        e.sections['Factual Evidence'].append(f"[Chunk ID: C{row['chunk_id']} | source ID: {row['source_id']} | file: {row['source_file']}]\n{row['content']}")
    e.sources=(get_query_diagnostics() or {})['retrieved_sources']
    e.diagnostics=dict(get_query_diagnostics() or {},method='bridge_shared_token')
    return e


def local_query(item,engine,builder,dataset):
    question=item.get('prompt',item.get('question',''))
    scope=f"{item['document_category']}/{item['document_set_id']}" if dataset=='aalcr' else ''
    start=time.perf_counter();bundle=engine.encode_query(question);encoded=time.perf_counter()
    e=evidence(engine.retrieve(question,bundle,scope));searched=time.perf_counter()
    if not e.sources or any(scope and not source['source_file'].startswith(scope+'/') for source in e.sources):
        raise RuntimeError('Missing or out-of-scope evidence')
    prompt,tokens=builder.build(question,e);assembled=time.perf_counter()
    diagnostics=e.diagnostics
    if diagnostics['query_performance']['encoded_context_texts']:
        raise RuntimeError('Shared-token query performed an extra context encoding')
    return {'question':question,'expected_answer':item.get('answer',item.get('expected_answer','')),
        'retrieval_time':assembled-start,'query_embedding_time':encoded-start,'index_search_time':searched-encoded,
        'context_assembly_time':assembled-searched,'context_tokens':tokens,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
        'retrieved_sources':e.sources,'retrieval_diagnostics':diagnostics,'query_segments':bundle.segments,
        'query_forward_calls':bundle.forward_calls,'dataset':dataset,'method':'bridge_shared_token'},prompt


def run_dataset(dataset,stage,api,builder,config,*,defer_replay=False):
    from rag_base.shared_token_bridge import SharedTokenBridge
    from benchmark.same_api_common import get_model
    import numpy as np
    from threadpoolctl import threadpool_limits
    record=next(x for x in config['datasets'] if x['dataset']==dataset)
    engine=SharedTokenBridge(ROOT,dataset,ROOT/Path(record['context_index']).parent,get_model())
    examples=read(ROOT/f'work/same_api_100/full_{dataset}_100_manifest.json')
    if stage=='smoke':
        examples=[examples[i] for i in [0,49,99]]
    revision=hashlib.sha256(json.dumps(source_hashes(),sort_keys=True).encode()).hexdigest()[:10]
    path=RESULTS/f'{dataset}_{stage}_shared_token_v1_{revision}.json'
    identity={'dataset':dataset,'questions':[x.get('prompt',x.get('question')) for x in examples],
              'model':api.model,'host':urlsplit(api.base).hostname,'index_identity':engine.index_identity,
              'routing':engine.routing,'source_sha256':source_hashes(),'workers':8,'context_cap':8000,'top_k':3}
    sidecar=path.with_suffix('.identity.json')
    if sidecar.exists() and read(sidecar)!=identity:
        raise RuntimeError('Shared-token answer checkpoint identity mismatch')
    write(sidecar,identity)
    rows=read(path) if path.exists() else []
    completed={row['question']:row for row in rows if row.get('answer') and not row.get('error')}
    def query(item):
        row,prompt=local_query(item,engine,builder,dataset)
        start=time.perf_counter();response=api.answer(prompt);finished=time.perf_counter()
        row.update(answer=response['text'],generation_time=finished-start,time=row['retrieval_time']+finished-start,
            model=api.model,response_model=response['response_model'],usage=response['usage'],generation_max_tokens=response['max_tokens'],
            protocol='shared-token-v1')
        return row
    try:
        with threadpool_limits(limits=1):
            local_query(examples[0],engine,builder,dataset)
            for attempt in range(3):
                pending=[item for item in examples if item.get('prompt',item.get('question')) not in completed]
                if not pending:
                    break
                with ThreadPoolExecutor(max_workers=8) as executor:
                    futures={executor.submit(query,item):item for item in pending}
                    for future in as_completed(futures):
                        item=futures[future]
                        try:
                            row=future.result();completed[row['question']]=row
                            write(path,[completed[x.get('prompt',x.get('question'))] for x in examples if x.get('prompt',x.get('question')) in completed])
                            print(json.dumps({'dataset':dataset,'stage':stage,'answers_done':len(completed),'total':len(examples)}),flush=True)
                        except Exception as error:
                            print(json.dumps({'dataset':dataset,'stage':stage,'retry':attempt+1,'error_type':type(error).__name__,'status':getattr(error,'status_code',None)}),flush=True)
            if len(completed)!=len(examples):
                raise RuntimeError(f'Incomplete answers: {dataset} {len(completed)}/{len(examples)}')
            if defer_replay:
                return {'dataset':dataset,'samples':len(examples),'prediction_file':str(path),'identity':identity,
                        'answers_complete':True,'replay_and_metrics_pending':True,'passed':False}
            replays=[]
            for item in examples:
                row,_=local_query(item,engine,builder,dataset)
                if row['prompt_sha256']!=completed[row['question']]['prompt_sha256']:
                    raise RuntimeError('Live/serial prompt mismatch with same loaded token index')
                replays.append(row)
            write(RUN/f'{dataset}_{stage}_serial.json',replays)
        from benchmark.evaluate_all_methods import evaluate_single_file
        metrics=evaluate_single_file(str(path),'Bridge RAG (shared token)',skip_bertscore=stage=='smoke')
        for key in ['ROUGE-1','ROUGE-2','ROUGE-L','BLEU']+(['BERTScore'] if stage=='full' else []):
            if metrics.get(key) is None or not np.isfinite(metrics[key]):
                raise RuntimeError('Missing answer quality metric: '+key)
        rows=[completed[x.get('prompt',x.get('question'))] for x in examples]
        routes={route:sum(x['retrieval_diagnostics']['query_performance']['route']==route for x in replays) for route in ['lightweight','refine']}
        routes['semantic_fallback']=sum(x['retrieval_diagnostics']['used_fallback'] for x in replays)
        result={'dataset':dataset,'samples':len(rows),'metrics':metrics,'prediction_file':str(path),'identity':identity,
            'serial_retrieval_replay':{'mean':statistics.mean(x['retrieval_time'] for x in replays),'p50':float(np.percentile([x['retrieval_time'] for x in replays],50)),
                'p95':float(np.percentile([x['retrieval_time'] for x in replays],95))},
            'serial_stages':{key:statistics.mean(x[key] for x in replays) for key in ['query_embedding_time','index_search_time','context_assembly_time']},
            'live_timing':{key:{'mean':statistics.mean(x[key] for x in rows)} for key in ['query_embedding_time','index_search_time','context_assembly_time','retrieval_time','generation_time','time']},
            'routing_counts':routes,'query_mean_segments':statistics.mean(x['query_segments'] for x in replays),
            'query_mean_forward_calls':statistics.mean(x['query_forward_calls'] for x in replays),'live_serial_prompt_matches':len(replays),
            'extra_context_forward_calls':0,'passed':True}
        write(path.with_suffix('.evaluation.json'),result)
        return result
    finally:
        engine.close()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',required=True,choices=['endpoint','smoke','full'])
    parser.add_argument('--datasets',nargs='+',default=['aalcr','medqa'],choices=['aalcr','medqa'])
    parser.add_argument('--defer-replay',action='store_true')
    args=parser.parse_args()
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    from benchmark.same_api_common import SharedAPI,BudgetedPromptBuilder
    api=SharedAPI()
    if api.model!='deepseek-v4.1-flash':
        raise RuntimeError('Experiment must use the same deepseek-v4.1-flash API')
    RUN.mkdir(parents=True,exist_ok=True)
    if args.stage=='endpoint':
        try:
            response=api.call('Return exactly SHARED_TOKEN_OK',kind='endpoint',max_tokens=32,thinking='disabled',cache=False)
            result={'passed':response['text']=='SHARED_TOKEN_OK','model':api.model,'response_model':response['response_model'],'host':urlsplit(api.base).hostname}
        except Exception as error:
            result={'passed':False,'error_type':type(error).__name__,'status':getattr(error,'status_code',None)}
        write(RUN/'endpoint_check.json',result);print(json.dumps(result),flush=True)
        raise SystemExit(0 if result['passed'] else 1)
    protected=protection();code=source_hashes()
    config=read(ROOT/'work/v4_run/full_report.json')
    for key,value in config['bridge_config'].items():
        os.environ['BRIDGE_MAX_DEPTH' if key=='max_hierarchy_depth' else 'BRIDGE_'+key.upper()]=str(int(value)) if isinstance(value,bool) else str(value)
    os.environ['BRIDGE_STRICT_PROVENANCE']='1'
    from rag_base.shared_token_context import TOKEN_CONTEXT_POLICY,TOKEN_QUERY_VERSION,ROUTING
    if args.stage=='full':
        gate=read(RUN/'smoke_report.json')
        if not gate['metadata']['passed'] or gate['metadata']['source_sha256']!=code or not set(args.datasets).issubset({x['dataset'] for x in gate['results']}):
            raise RuntimeError('Passing current-code smoke results required on both benchmarks')
        if not args.defer_replay and not read(RUN/'index_build_report.json')['passed']:
            raise RuntimeError('Complete full-corpus token indices required')
    import torch
    torch.set_num_threads(1)
    report={'metadata':{'passed':False,'stage':args.stage,'query_version':TOKEN_QUERY_VERSION,'context_policy':TOKEN_CONTEXT_POLICY,
        'model':api.model,'host':urlsplit(api.base).hostname,'source_sha256':code,'routing':ROUTING,'bridge_config':asdict(__import__('rag_base.bridge_enhancements',fromlist=['BridgeConfig']).BridgeConfig.from_env()),
        'started_at':datetime.now(timezone.utc).isoformat(),'workers':8,'serial_workers':1,'source_only_full_index':True},'results':[]}
    report_path=RUN/(args.stage+'_report.json')
    if report_path.exists():
        previous=read(report_path)
        if previous.get('metadata',{}).get('source_sha256')==code:
            report['results']=[result for result in previous.get('results',[]) if result['dataset'] not in args.datasets]
    write(report_path,report)
    write(PROJECT/'work/ACTIVE_SHARED_TOKEN_RUN.json',{'stage':args.stage,'pid':os.getpid(),'report':str(report_path)})
    for dataset in args.datasets:
        report['results'].append(run_dataset(dataset,args.stage,api,BudgetedPromptBuilder(),config,defer_replay=args.defer_replay));write(report_path,report)
    assert all(sha(path)==digest for path,digest in protected.items())
    assert source_hashes()==code
    report['metadata'].update(passed=not args.defer_replay,answers_only=args.defer_replay,finished_at=datetime.now(timezone.utc).isoformat(),protected_files_verified=len(protected))
    write(report_path,report)
    write(PROJECT/'work/ACTIVE_SHARED_TOKEN_RUN.json',{'stage':args.stage+'_complete','pid':None,'report':str(report_path)})
    print(json.dumps({'passed':True,'stage':args.stage,'results':len(report['results'])}),flush=True)


if __name__=='__main__':
    os.chdir(ROOT);main()
