"""Frozen guarded-exchange experiment. The judge sees only the query and in-pool originals."""
import argparse
import json
import math
from pathlib import Path
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

from benchmark.run_bridge_child_relation import (
    CONFIG, DATASETS, GENERATION, ROOT, OUTPUTS, OUT as V9, V8, Corpus, GenerationCorpus,
    ExactBridgeRecovery, aalcr_source_files, api_client, baseline_record, configure, digest,
    panel_path, read_json, render_answer, sha, subject, verify_files, write_json,
)
from benchmark.run_bridge_coverage import MODEL
from rag_base.api_budget import summary_request
from rag_base.bridge_guarded_exchange import GuardedExchangeBridge

OUT=OUTPUTS/"bridge-guarded-exchange-v10-verified"


def manifest():
    paths=[Path(__file__).resolve(), ROOT/"rag_base/bridge_guarded_exchange.py", ROOT/"rag_base/bridge_child_relation.py",
           ROOT/"rag_base/bridge_evidence_groups.py", ROOT/"rag_base/bridge_parent_navigation.py",
           V8/"report.json", V9/"report.json", V8/"loss_audit.json"]
    for d in DATASETS:
        paths.extend([V8/d/"prepared.json",V8/d/"predictions.json",V9/d/"prepared.json",
                      V9/d/"operation_predictions.json",Path(baseline_record(d)["prediction_file"]),panel_path(d)])
    return {str(p):digest(p) for p in paths}


class Verifier:
    def __init__(self,api):
        self.api=api
        self.last=None

    def __call__(self,prompt):
        start=time.perf_counter()
        resp=summary_request(lambda:self.api.client().chat.completions.create(
            model=self.api.model, temperature=0,max_tokens=512,extra_body={"thinking":{"type":"disabled"}},
            messages=[{"role":"system","content":"Review evidence conservatively. Return the requested JSON object."},
                      {"role":"user","content":prompt}]))
        elapsed=time.perf_counter()-start
        assert resp.model==MODEL
        choice=resp.choices[0]
        self.last={"seconds":elapsed,"finish":choice.finish_reason,"model":resp.model,
                   "prompt_sha256":sha(prompt),"usage":resp.usage.model_dump() if resp.usage else None}
        if choice.finish_reason!="stop":
            return {"swap":False,"reason":"provider_"+str(choice.finish_reason)}
        raw=(choice.message.content or "").strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            parsed=json.loads(raw)
        except ValueError:
            parsed={}
        return parsed if isinstance(parsed,dict) else {}


def retrieve(d,indices,where):
    import tiktoken
    path=where/d/"prepared.json"
    saved=read_json(path) if path.exists() else []
    finished={row["question_index"] for row in saved}
    if all(i in finished for i in indices):
        return saved
    panel=read_json(panel_path(d))
    archive=read_json(V9/d/"prepared.json")
    examples=d in GENERATION
    corpus=GenerationCorpus(d) if examples else Corpus(d)
    if examples:
        corpus.load_vectors()
    corpus.warm_dense()
    engine=ExactBridgeRecovery(ROOT,d,corpus.v4_work,batch_size=2,entities_file=getattr(corpus,"entities_file",None))
    tokenizer=tiktoken.get_encoding("cl100k_base")
    judge=Verifier(api_client())
    try:
        model=GuardedExchangeBridge(corpus,engine,tokenizer,CONFIG,judge)
        def prepare(i,warm=False):
            item,old=panel[i],archive[i]
            query=subject(item,d)
            assert (i,query,item["answer"])==(old["question_index"],old["question"],old["expected_answer"])
            files=aalcr_source_files(item) if d=="aalcr" else None
            scope=f"{item['document_category']}/{item['document_set_id']}" if d=="aalcr" else ""
            start=time.perf_counter()
            enc=model.encode(query)
            pool=model.score_candidates(query,enc,scope,files)
            ids=old["candidate_ids"]
            if pool.ids!=ids:
                pool=model.score_candidate_ids(enc,ids,pool.bridge_ids.intersection(ids),pool.bridge_fallback)
            ranked,initial,bound=model.initial(query,enc,pool,examples)
            base_done=time.perf_counter()
            judge.last=None
            proposal=None if bound else model.propose(query,ranked,initial,examples)
            if warm:
                return
            result,decision=model.resolve(initial,proposal)
            context,tokens,sources=result
            prompt=render_answer(d,context,query)
            elapsed=time.perf_counter()-start
            ctrl_start=time.perf_counter()
            ctrl=render_answer(d,initial[0],query)
            ctrl_s=base_done-start+time.perf_counter()-ctrl_start
            assert ids==pool.ids and set(sources)<=set(ids) and tokens==len(tokenizer.encode(context,disallowed_special=()))<=2800
            if decision["status"]=="accepted":
                gone,new=decision["old"],decision["new"]
                assert initial[0].count(model.block(gone))==1 and context==initial[0].replace(model.block(gone),model.block(new),1)
                assert len(sources)==len(initial[2]) and set(sources)^set(initial[2])=={gone,new}
            else:
                assert initial==result
            return {"question_index":i,"question":query,"expected_answer":old["expected_answer"],"candidate_ids":ids,
                    "prompt":prompt,"prompt_sha256":sha(prompt),"task_id":f"{d}:{i}:{sha(prompt)}","sources":sources,
                    "context_tokens":tokens,"operation_bound":bound,"retrieval_time":elapsed,
                    "control_prompt":ctrl,"control_sha256":sha(ctrl),"control_sources":initial[2],"control_s":ctrl_s,
                    "archive_control_matches":sha(ctrl)==old["operation"]["prompt_sha256"],
                    "proposal":proposal,"verifier":judge.last,"decision":decision}
        prepare(indices[0],True)
        for i in indices:
            if i in finished:
                continue
            row=prepare(i)
            saved.append(row)
            write_json(path,sorted(saved,key=lambda r:r["question_index"]))
            if len(indices)<=16 or len(saved)%10==0:
                print(d,i,"prepared",len(saved),"decision",row["decision"]["status"],flush=True)
        return sorted(saved,key=lambda r:r["question_index"])
    finally:
        engine.close()


def answer(panel,directory):
    api=api_client()
    path=directory/"answers.json"
    done=read_json(path) if path.exists() else {}
    jobs={r["task_id"]:r for rows in panel.values() for r in rows}
    assert set(done)<=set(jobs)
    def ask(r):
        try:
            result=api.answer(r["prompt"])
        except RuntimeError as exc:
            if str(exc)!="Incomplete answer (finish_reason=content_filter)":
                raise
            return {"answer":None,"model":MODEL,"finish_reason":"content_filter","prompt_sha256":r["prompt_sha256"]}
        assert result["response_model"]==MODEL and result["finish_reason"]=="stop"
        return {"answer":result["text"],"model":result["response_model"],"usage":result["usage"],
                "finish_reason":result["finish_reason"],"prompt_sha256":r["prompt_sha256"]}
    with ThreadPoolExecutor(max_workers=16) as executor:
        futures={executor.submit(ask,r):key for key,r in jobs.items() if key not in done}
        for f in as_completed(futures):
            key=futures[f]
            done[key]=f.result()
            write_json(path,done)
            if len(done)%25==0 or len(done)==len(jobs):
                print("answer",len(done),len(jobs),flush=True)
    assert len(done)==len(jobs)
    return done


def main():
    import torch
    from threadpoolctl import threadpool_limits
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("probe","sixteen","full","answer"))
    stage=p.parse_args().stage
    configure()
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore",message=r"\[W036\].*")
    index=OUT/"manifest.json"
    if not index.exists():
        assert stage=="probe"
        write_json(index,manifest())
    guard=read_json(index)
    verify_files(guard)
    with threadpool_limits(1):
        if stage=="probe":
            rows=retrieve("medqa",[83],OUT/"probe83")
            ans=answer({"medqa":rows},OUT/"probe83")
            print("Q83 source included",148964 in rows[0]["sources"],"decision",rows[0]["decision"],ans[rows[0]["task_id"]]["answer"])
        elif stage=="sixteen":
            assert (OUT/"probe83"/"answers.json").exists()
            ids=read_json(V8/"loss_audit.json")["medqa"]["more_reference_terms_available_in_pool"]
            rows=retrieve("medqa",ids,OUT/"diagnostic16")
            answer({"medqa":rows},OUT/"diagnostic16")
        elif stage=="full":
            assert len(read_json(OUT/"diagnostic16"/"answers.json"))==16
            for d in DATASETS:
                retrieve(d,range(100),OUT)
        else:
            panels={d:read_json(OUT/d/"prepared.json") for d in DATASETS}
            assert all(len(rows)==100 for rows in panels.values())
            answer(panels,OUT)
    verify_files(guard)


if __name__=="__main__":
    main()
