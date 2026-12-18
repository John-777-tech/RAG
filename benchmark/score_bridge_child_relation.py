"""Reference-dependent evaluation only. The selectors and frozen prompts never see labels."""
from statistics import mean
import math
import re

from benchmark.evaluate_all_methods import evaluate_single_file, extract_answer_from_text
from benchmark.run_bridge_child_relation import ARMS, OUT, ROOT, V8, response_key
from benchmark.run_bridge_coverage import MODEL
from benchmark.run_bridge_fact_spans import baseline_record
from benchmark.run_zip_entity_study import QUALITY
from benchmark.same_api_common import read_json, sha, write_json
from benchmark.score_bridge_parent_navigation import SCORER, comparison, content, baseline_rows
from rag_base.bridge_coverage import terms


def medqa_review(rows, answers):
    ids = read_json(V8 / "loss_audit.json")["medqa"]["more_reference_terms_available_in_pool"]
    files = read_json(ROOT / "extracted_data/medqa_textbook/medqa_chunks_metadata.json")["file_chunks_map"]
    chunks = [s.strip() for f, chunk_list in files.items() if not f.startswith("__") for s in chunk_list]
    archived = read_json(V8 / "medqa/predictions.json")
    reviews = []
    for i in ids:
        r = rows[i]
        q, ref = r["question"], r["expected_answer"]
        target = terms(ref) - terms(q)
        old = archived[i]
        def excerpts(parts):
            matches = []
            for cid, start, end in parts:
                body = chunks[cid][start:end]
                for match in re.finditer(r"(?s).+?(?:[.!?](?=\s)|\Z)",body):
                    s = match.group().strip()
                    bag = terms(s)
                    hits = sorted(target & bag)
                    if not hits:
                        continue
                    matches.append((len(hits),len(terms(q)&bag)/(1+len(bag))**.5,cid,s,hits))
            matches.sort(key=lambda x:(-x[0],-x[1],x[2]))
            return [{"chunk":cid,"source_text":s,"matched_terms":hits} for _,_,cid,s,hits in matches[:3]]
        extra = [(c,0,len(chunks[c])) for c in r["candidate_ids"] if c not in old["sources"]]
        reviews.append({"id":i,"query":q,"reference":ref,"v8_answer":old["answer"],
                        "both_answer":answers[response_key("medqa",i,r["both"])]["answer"],
                        "candidate_only_excerpts":excerpts(extra), "both_visible_excerpts":excerpts(r["both"]["origins"]),
                        "both_origins":r["both"]["origins"]})
    write_json(OUT / "medqa_16.json",reviews)


def score(panels, answers):
    history = read_json(V8 / "report.json")["panels"]
    report = {"model":MODEL,"evidence_token_cap":2800, "candidate_expansion":False,
              "comparators":"Highest archived ROUGE-1 baseline separately for each dataset.",
              "coverage":"Mean visible fraction of reference terms absent from question, excluding source labels and empty targets.",
              "time":"Warm single-worker full retrieval: encode to rendered prompt. Shared stages are timed once per question; each arm includes exactly the stages it executes. Archived comparators use full retrieval timers.",
              "counts": read_json(OUT / "counts.json"), "panels":{}}
    for d, rows in panels.items():
        assert len(rows)==100
        rec = baseline_record(d)
        base = read_json(rec["prediction_file"])
        base_prompts = baseline_rows(d,rec["method"])
        archive = read_json(V8/d/"predictions.json")
        archive_prompts = read_json(V8/d/"prepared.json")
        records = {a:[] for a in ARMS}
        paired = []
        for i,r in enumerate(rows):
            q,ref = r["question"],r["expected_answer"]
            assert all((p["question_index"],p["question"],p["expected_answer"]) == (i,q,ref)
                       for p in (r,base[i],base_prompts[i],archive[i],archive_prompts[i]))
            assert r["candidate_ids"] == archive_prompts[i]["candidate_ids"]
            preds = {"baseline":base[i],"v8":archive[i]}
            prompts = {"baseline":base_prompts[i],"v8":archive_prompts[i]["v8"]}
            for a in ARMS:
                pr = r[a]
                ans = answers[response_key(d,i,pr)]
                assert ans["model"] == MODEL
                if ans["finish_reason"] == "content_filter":
                    assert ans["answer"] is None and (d,i,pr["prompt_sha256"]) == filtered_identity()
                else:
                    assert ans["response_model"] == MODEL and ans["finish_reason"] == "stop"
                preds[a],prompts[a] = ans,pr
                records[a].append({k:r[k] for k in ("question","expected_answer","question_index")} |
                                  {k:pr[k] for k in ("context_tokens","sources","origins","retrieval_time")} | ans)
            target = terms(ref)-terms(q)
            item = {"i":i,"operation_bound":r["operation_bound"],"rouge1":{},"coverage":{}}
            for k,pr in prompts.items():
                assert sha(pr["prompt"]) == pr["prompt_sha256"] == preds[k]["prompt_sha256"]
                score1 = SCORER.score(ref,extract_answer_from_text(preds[k]["answer"] or ""))["rouge1"].fmeasure
                body = content(pr["prompt"],q,d,baseline=k=="baseline")
                item["rouge1"][k] = score1
                item["coverage"][k] = len(target & terms(body))/len(target) if target else None
            paired.append(item)
        write_json(OUT/d/"paired.json",paired)
        h = history[d]
        metrics = {k:h["quality"][k] for k in ("v8","baseline")}
        times = {k:h["timing_s"][k] for k in ("v8","baseline")}
        identical = {}
        for a,observations in records.items():
            path = OUT/d/(a+"_predictions.json")
            write_json(path,observations)
            key = tuple(row["answer"] for row in observations)
            if key not in identical:
                if key == tuple(row["answer"] for row in archive):
                    identical[key] = metrics["v8"]
                else:
                    complete = [o for o in observations if o["finish_reason"]=="stop"]
                    eval_path = path
                    if len(complete)!=100:
                        eval_path = OUT / d / (a+"_completed_predictions.json")
                        write_json(eval_path,complete)
                    result = evaluate_single_file(str(eval_path),d+" "+a)
                    assert result["samples"]==len(complete) and all(math.isfinite(result[m]) and result[m]>0 for m in QUALITY)
                    identical[key] = {m: result[m]*len(complete)/100 for m in QUALITY}
            metrics[a] = identical[key]
            times[a] = mean(row["retrieval_time"] for row in observations)
        scores = {k:[p["rouge1"][k] for p in paired] for k in metrics}
        assert all(abs(mean(v)-metrics[k]["ROUGE-1"])<1e-9 for k,v in scores.items())
        pairs = [(a,"control") for a in ARMS[1:]] + [("both",k) for k in ("v8","baseline","relation","operation")]
        effects = {a+" minus "+b:comparison(scores[a],scores[b]) for a,b in pairs}
        eligible = [p for p in paired if p["coverage"]["control"] is not None]
        report["panels"][d] = {"baseline":rec["method"],"quality":metrics,"seconds":times,
            "tokens":{a:mean(r[a]["context_tokens"] for r in rows) for a in ARMS},
            "coverage_n":len(eligible),"coverage":{k:mean(p["coverage"][k] for p in eligible) for k in metrics},
            "operation_bound":sum(r["operation_bound"] for r in rows),
            "changed_from_control":{a:sum(r[a]["prompt_sha256"]!=r["control"]["prompt_sha256"] for r in rows) for a in ARMS},
            "archived_control_matches":sum(r["control"]["prompt_sha256"]==p["v8"]["prompt_sha256"] for r,p in zip(rows,archive_prompts)),
            "paired_effects":effects}
        missing = sorted({row["question_index"] for group in records.values() for row in group if row["finish_reason"]!="stop"})
        if missing:
            common = {}
            cached = {}
            for name,group in dict(records,baseline=base,v8=archive).items():
                valid = [row for row in group if row["question_index"] not in missing]
                key = tuple(row["answer"] for row in valid)
                if key not in cached:
                    path = OUT/d/("common_"+name+".json")
                    write_json(path,valid)
                    result=evaluate_single_file(str(path),d+" common "+name)
                    assert result["samples"]==len(valid) and all(math.isfinite(result[m]) for m in QUALITY)
                    cached[key]={m:result[m] for m in QUALITY}
                common[name]=cached[key]
            report["panels"][d]["common_completed"]={"n":100-len(missing),"excluded_ids":missing,"quality":common}
        print(d,{a:round(metrics[a]["ROUGE-1"],4) for a in metrics},flush=True)
        write_json(OUT/"report.json",report)
    medqa_review(panels["medqa"],answers)


def filtered_identity():
    meta=read_json(OUT/"generation_exception.json")
    assert meta["reason"]=="Incomplete answer (finish_reason=content_filter)"
    return meta["dataset"],meta["index"],meta["prompt_sha256"]


if __name__=="__main__":
    import torch
    from threadpoolctl import threadpool_limits
    from benchmark.run_bridge_child_relation import DATASETS, verify_files
    protected=read_json(OUT/"manifest.json")
    verify_files(protected)
    torch.set_num_threads(1)
    panels={d:read_json(OUT/d/"prepared.json") for d in DATASETS}
    answers=read_json(OUT/"answer_checkpoint.json")
    keys=set()
    historic=set()
    for d,rows in panels.items():
        old=read_json(V8/d/"predictions.json")
        for r in rows:
            i=r["question_index"]
            for a in ARMS:
                key=response_key(d,i,r[a])
                keys.add(key)
                if r[a]["prompt_sha256"]==old[i]["prompt_sha256"]:
                    historic.add(key)
    if keys!=set(answers):
        d,i,fingerprint=filtered_identity()
        assert keys-set(answers)=={f"{d}:{i}:{fingerprint}"} and not(set(answers)-keys)
        answers[f"{d}:{i}:{fingerprint}"]={"answer":None,"finish_reason":"content_filter","model":MODEL,
            "response_model":None,"prompt_sha256":fingerprint}
    failures=sum(v["finish_reason"]!="stop" for v in answers.values())
    write_json(OUT/"counts.json",{"unique":len(keys),"v8_reuse":len(historic),
        "new_unique":len(keys)-len(historic),"new_completed":len(keys)-len(historic)-failures,"filtered":failures})
    with threadpool_limits(1):
        score(panels,answers)
    verify_files(protected)
