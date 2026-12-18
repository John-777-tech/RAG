"""Question-paired answer analysis; references are used only in this evaluator."""
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'work/same_api_100/deps'))
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
from benchmark.run_shared_token_experiment import read,write


def main():
    import numpy as np
    from rouge_score import rouge_scorer
    from benchmark.evaluate_all_methods import extract_answer_from_text
    run=ROOT/'work/shared_token_recovery'
    full=read(run/'full_report.json');routing=read(run/'routing_paired_report.json')
    assert full['passed'] and routing['passed']
    scorer=rouge_scorer.RougeScorer(['rouge1'],use_stemmer=True)
    def scores(rows):
        result={}
        for row in rows:
            reference=row['expected_answer']
            if isinstance(reference,list):reference=' '.join(str(x) for x in reference if x)
            result[row['question']]=scorer.score(str(reference),extract_answer_from_text(row['answer']))['rouge1'].fmeasure
        return result
    summaries=[]
    for dataset in ['aalcr','medqa']:
        variants={x['variant']:x for x in full['datasets'] if x['dataset']==dataset}
        rows={name:read(x['prediction_file']) for name,x in variants.items()}
        values={name:scores(x) for name,x in rows.items()}
        questions=[x['question'] for x in rows['exact']]
        differences=np.array([values['exact'][q]-values['token_no_route'][q] for q in questions])
        rng=np.random.default_rng(42)
        bootstrap=differences[rng.integers(0,len(differences),size=(10000,len(differences)))].mean(axis=1)
        for name,v in values.items():
            assert abs(float(np.mean(list(v.values())))-variants[name]['metrics']['ROUGE-1'])<1e-12
        routes=next(x for x in routing['datasets'] if x['dataset']==dataset)
        route_scores={x['mode']:scores(read(x['prediction_file'])) for x in routes['results']}
        identical=np.array([a['prompt_sha256']==b['prompt_sha256'] for a,b in zip(rows['exact'],rows['token_no_route'])])
        old_rows=read(ROOT/f'benchmark/results/same_api_100/{dataset}_bridge_100_same-api-100-v1.json')
        historical={x['question']:x for x in old_rows}
        restored=[x for x in rows['exact'] if x['prompt_sha256']==historical[x['question']]['prompt_sha256']]
        old_values=scores(old_rows)
        summaries.append({'dataset':dataset,'samples':100,
            'recovery_minus_token_no_route_r1':float(differences.mean()),
            'question_paired_bootstrap_r1_95ci':[float(x) for x in np.percentile(bootstrap,[2.5,97.5])],
            'bootstrap_seed':42,'bootstrap_replicates':10000,
            'routing_on_minus_off_r1':float(np.mean([route_scores['on'][q]-route_scores['off'][q] for q in questions])),
            'same_round_identical_prompts':int(identical.sum()),
            'same_round_identical_prompt_mean_r1_difference':float(differences[identical].mean()) if identical.any() else None,
            'same_round_changed_prompt_mean_r1_difference':float(differences[~identical].mean()) if (~identical).any() else None,
            'historically_restored_prompt_count':len(restored),
            'historically_restored_prompt_mean_r1_difference':float(np.mean([values['exact'][x['question']]-old_values[x['question']] for x in restored])),
            'per_question':[{'question':q,'exact_r1':values['exact'][q],'token_no_route_r1':values['token_no_route'][q]} for q in questions]})
    write(run/'paired_answer_analysis.json',{'passed':True,'datasets':summaries,
        'limitation':'One answer draw per algorithm/question. Bootstrap resamples questions; it does not estimate repeated provider/backend variance.'})


if __name__=='__main__':main()
