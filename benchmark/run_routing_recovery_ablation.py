"""Confidence-route on/off with the same filter, Query and document sidecar.

Identical complete Prompts share the same measured API answer. Any reload
changes relative to the earlier paired run are refreshed for BOTH controls,
so they cannot masquerade as effects of confidence routing.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'work/same_api_100/deps'))
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
from benchmark.run_shared_token_experiment import read,write,sha,protection,local_query
from benchmark.verify_exact_bridge_recovery import configure

OUT=ROOT/'work/shared_token_recovery'


def main():
    config=configure()
    from benchmark.same_api_common import SharedAPI,PromptBuilder,get_model
    from rag_base.shared_token_bridge import SharedTokenBridge
    from rag_base.shared_token_context import ROUTING
    from benchmark.evaluate_all_methods import evaluate_single_file
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    full=read(OUT/'full_report.json');assert full['passed']
    protected=protection();api=SharedAPI();assert api.model=='deepseek-v4.1-flash'
    report={'passed':False,'stage':'routing_paired','datasets':[],
            'protocol':'Same loaded filter for route on/off; identical Prompts share one measured answer',
            'source_sha256':{str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}}
    for dataset in ['aalcr','medqa']:
        record=next(x for x in config['datasets'] if x['dataset']==dataset)
        examples=read(ROOT/f'work/same_api_100/full_{dataset}_100_manifest.json')
        previous=next(x for x in full['datasets'] if x['dataset']==dataset and x['variant']=='token_no_route')
        answers={x['prompt_sha256']:x for x in read(previous['prediction_file'])}
        cache_path=OUT/f'{dataset}_routing_answer_cache.json'
        if cache_path.exists(): answers.update(read(cache_path))
        engine=SharedTokenBridge(ROOT,dataset,ROOT/Path(record['context_index']).parent,get_model())
        prepared={'off':[],'on':[]};prompts={};builder=PromptBuilder()
        try:
            with threadpool_limits(limits=1):
                for item in examples:
                    for mode in ['off','on']:
                        engine.routing=dict(ROUTING,enabled=mode=='on')
                        row,prompt=local_query(item,engine,builder,dataset)
                        prepared[mode].append(row);prompts[row['prompt_sha256']]=prompt
        finally: engine.close()
        needed=[key for key in prompts if key not in answers]
        def fetch(key):
            start=time.perf_counter();response=api.answer(prompts[key])
            return key,{'answer':response['text'],'model':api.model,'response_model':response['response_model'],
                'generation_time':time.perf_counter()-start,'usage':response['usage'],'generation_max_tokens':response['max_tokens']}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for future in as_completed([pool.submit(fetch,key) for key in needed]):
                key,row=future.result();answers[key]=row;write(cache_path,answers)
                print(json.dumps({'dataset':dataset,'routing_new_answers':len(answers),'new_requests_needed':len(needed)}),flush=True)
        summaries=[]
        with threadpool_limits(limits=1):
            for mode,rows in prepared.items():
                for row in rows:
                    answer=answers[row['prompt_sha256']]
                    row.update({key:answer[key] for key in ['answer','model','response_model','generation_time','usage','generation_max_tokens'] if key in answer})
                    row['time']=row['retrieval_time']+row['generation_time']
                path=OUT/f'{dataset}_routing_{mode}_answers.json';write(path,rows)
                metrics=evaluate_single_file(str(path),'routing '+mode)
                summaries.append({'mode':mode,'metrics':metrics,'prediction_file':str(path),'samples':len(rows)})
        changed=[i for i,(a,b) in enumerate(zip(prepared['off'],prepared['on'])) if a['prompt_sha256']!=b['prompt_sha256']]
        report['datasets'].append({'dataset':dataset,'samples':100,'changed_prompt_indices':changed,
            'new_api_answers':len(needed),'results':summaries,
            'identical_prompt_answers_shared':100-len(changed)})
        write(OUT/'routing_paired_report.json',report)
    assert all(sha(path)==digest for path,digest in protected.items())
    report.update(passed=True,protected_files_unchanged=True)
    write(OUT/'routing_paired_report.json',report)


if __name__=='__main__':main()
