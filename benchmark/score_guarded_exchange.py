"""Evaluate frozen completions; all use of reference answers happens here."""
from collections import Counter
import math
from statistics import mean

import numpy as np

from benchmark.run_bridge_guarded_exchange import OUT,V8,V9,DATASETS,MODEL,baseline_record,read_json,write_json,sha,verify_files
from benchmark.run_zip_entity_study import QUALITY
from benchmark.evaluate_all_methods import evaluate_single_file,extract_answer_from_text
from benchmark.score_bridge_parent_navigation import SCORER,comparison,content,baseline_rows
from rag_base.bridge_coverage import terms


def one(ref,ans):
    return SCORER.score(ref,extract_answer_from_text(ans or ""))["rouge1"].fmeasure


def aggregate(path,records,name):
    complete=[r for r in records if r.get("finish_reason","stop")=="stop"]
    write_json(path,complete)
    m=evaluate_single_file(str(path),name)
    assert m["samples"]==len(complete) and all(math.isfinite(m[k]) and m[k]>0 for k in QUALITY)
    return {k:m[k]*len(complete)/len(records) for k in QUALITY}


def evaluate():
    verify_files(read_json(OUT/"manifest.json"))
    answers=read_json(OUT/"answers.json")
    assert len(answers)==400
    history=read_json(V9/"report.json")["panels"]
    out={"model":MODEL,"n_per_panel":100,"evidence_tokens":2800,"panels":{}}
    studies={}
    diagnostics=[]
    diagnostic_ids=read_json(V8/"loss_audit.json")["medqa"]["more_reference_terms_available_in_pool"]
    for d in DATASETS:
        h=history[d]
        rows=read_json(OUT/d/"prepared.json")
        v8=read_json(V8/d/"predictions.json")
        v9=read_json(V9/d/"operation_predictions.json")
        archive=read_json(V9/d/"prepared.json")
        baseline=read_json(baseline_record(d)["prediction_file"])
        baseline_preps=baseline_rows(d,h["baseline"])
        records=[]
        pairs=[]
        for i,r in enumerate(rows):
            q,ref=r["question"],r["expected_answer"]
            ans=answers[r["task_id"]]
            assert ans["model"]==MODEL and ans["prompt_sha256"]==r["prompt_sha256"]==sha(r["prompt"])
            assert (r["question_index"],q,ref)==(i,q,ref) and r["candidate_ids"]==archive[i]["candidate_ids"]
            assert all((s["question_index"],s["question"],s["expected_answer"])==(i,q,ref) for s in [v8[i],v9[i],baseline[i],baseline_preps[i]])
            assert v9[i]["prompt_sha256"]==sha(archive[i]["operation"]["prompt"])
            assert baseline[i]["prompt_sha256"]==sha(baseline_preps[i]["prompt"])
            assert (r["decision"]["status"]=="accepted")==(r["prompt_sha256"]!=r["control_sha256"])
            visible=content(r["prompt"],q,d)
            target=terms(ref)-terms(q)
            coverage=len(terms(visible)&target)/len(target) if target else None
            rec={k:r[k] for k in ("question_index","question","expected_answer","retrieval_time","context_tokens","sources")}
            records.append(rec|ans)
            p={"index":i,"accepted":r["decision"]["status"]=="accepted","control_matches":r["archive_control_matches"],
               "coverage":coverage,"rouge1":{"v10":one(ref,ans["answer"]),"v8":one(ref,v8[i]["answer"]),
               "operation":one(ref,v9[i]["answer"]),"baseline":one(ref,baseline[i]["answer"])}}
            pairs.append(p)
            if d=="medqa" and i in diagnostic_ids:
                diagnostics.append({"id":i,"question":q,"reference":ref,"proposal":None if r["proposal"] is None else r["proposal"]["allowed"],
                    "decision":r["decision"],"v8_answer":v8[i]["answer"],"operation_answer":v9[i]["answer"],
                    "v10_answer":ans["answer"],"rouge1":p["rouge1"],"sources":r["sources"]})
        assert len(records)==100
        write_json(OUT/d/"predictions.json",records)
        write_json(OUT/d/"paired.json",pairs)
        metrics=aggregate(OUT/d/"completed.json",records,d+" guarded")
        qmetrics={k:h["quality"][k] for k in ("v8","operation","baseline")}|{"v10":metrics}
        levels={k:[p["rouge1"][k] for p in pairs] for k in qmetrics}
        assert all(abs(mean(v)-qmetrics[k]["ROUGE-1"])<1e-8 for k,v in levels.items())
        eligible=[p["coverage"] for p in pairs if p["coverage"] is not None]
        assert len(eligible)==h["coverage_n"]
        matched=[p for p in pairs if p["control_matches"]]
        changed=[p for p in matched if p["accepted"]]
        neutral=[p["rouge1"]["v10" if p["accepted"] else "operation"] for p in matched]
        times=[r["retrieval_time"] for r in rows]
        stamps=[r["verifier"]["seconds"] if r["verifier"] else 0. for r in rows]
        assert all(0<=s<=t for s,t in zip(stamps,times))
        counts=Counter(r["decision"]["status"] for r in rows)
        out["panels"][d]={"baseline":h["baseline"],"quality":qmetrics,
            "coverage":{k:h["coverage"][k] for k in ("v8","operation","baseline")}|{"v10":mean(eligible)},
            "coverage_n":len(eligible),"seconds":{k:h["seconds"][k] for k in ("v8","operation","baseline")}|{"v10":mean(times)},
            "seconds_p95":float(np.percentile(times,95)),"verifier_mean_over_all_s":mean(stamps),
            "actual_tokens_mean":mean(r["context_tokens"] for r in rows),"actual_tokens_max":max(r["context_tokens"] for r in rows),
            "paired_control_mean_s":mean(r["control_s"] for r in rows),"operation_hits":sum(r["operation_bound"] for r in rows),
            "judge_calls":sum(r["verifier"] is not None for r in rows),"decisions":dict(counts),"control_matches":len(matched),
            "completed":sum(r["finish_reason"]=="stop" for r in records),"paired":{k:comparison(levels["v10"],levels[k]) for k in ("v8","operation","baseline")},
            "controlled_effect":comparison(neutral,[p["rouge1"]["operation"] for p in matched]),
            "changed_matched":len(changed),"changed_only_delta":mean(p["rouge1"]["v10"]-p["rouge1"]["operation"] for p in changed) if changed else None}
        print(d,qmetrics["v10"],counts,flush=True)
        studies[d]=records
    write_json(OUT/"report.json",out)
    write_json(OUT/"medqa16_review.json",diagnostics)
    verify_files(read_json(OUT/"manifest.json"))


if __name__=="__main__":
    import torch
    torch.set_num_threads(1)
    evaluate()
