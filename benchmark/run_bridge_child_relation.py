"""Paired 2x2 child selection / operation-binding experiment with frozen v8 candidate IDs."""
import argparse
from pathlib import Path
from time import perf_counter
import warnings

from benchmark.run_bridge_parent_navigation import (
    CONFIG, DATASETS, GENERATION, ROOT, OUTPUTS, OUT as V8, PROBES, Corpus, GenerationCorpus,
    ExactBridgeRecovery, aalcr_source_files, api_client, configure, digest, generate, panel_path,
    read_json, render_answer, sha, subject, task, verify_files, write_json, baseline_record,
)
from rag_base.bridge_child_relation import ChildRelationBridge
from rag_base.bridge_evidence_groups import CoherentBridge
from rag_base.bridge_coverage import HEADING

OUT = OUTPUTS / "bridge-child-relation-v9"
ARMS = ("control", "relation", "operation", "both")


def timed(fn):
    t = perf_counter()
    value = fn()
    return value, perf_counter() - t


def protect():
    paths = [V8 / "report.json", V8 / "loss_audit.json", V8 / "manifest.json",
             Path(__file__).resolve(), ROOT / "rag_base/bridge_child_relation.py"]
    for d in DATASETS:
        paths.extend((V8 / d / "prepared.json", V8 / d / "predictions.json", panel_path(d),
                      Path(baseline_record(d)["prediction_file"])))
    return {str(path): digest(path) for path in paths}


def prepare(d, indices):
    import tiktoken

    panel = read_json(panel_path(d))
    archive = read_json(V8 / d / "prepared.json")
    examples = d in GENERATION
    corpus = GenerationCorpus(d) if examples else Corpus(d)
    if examples:
        corpus.load_vectors()
    corpus.warm_dense()
    engine = ExactBridgeRecovery(ROOT, d, corpus.v4_work, batch_size=2,
                                 entities_file=getattr(corpus, "entities_file", None))
    encoding = tiktoken.get_encoding("cl100k_base")
    try:
        model = ChildRelationBridge(corpus, engine, encoding, CONFIG)

        def measure(i):
            item, old = panel[i], archive[i]
            q = subject(item, d)
            assert (i,q,item["answer"]) == (old["question_index"],old["question"],old["expected_answer"])
            frozen = old["candidate_ids"]
            allowed = aalcr_source_files(item) if d == "aalcr" else None
            scope = f"{item['document_category']}/{item['document_set_id']}" if allowed else ""
            t = perf_counter()
            enc = model.encode(q)
            pool = model.score_candidates(q, enc, scope, allowed)
            if pool.ids != frozen:
                pool = model.score_candidate_ids(enc, frozen, pool.bridge_ids.intersection(frozen), pool.bridge_fallback)
            assert pool.ids == frozen
            ranked = model.rank_with_parents(enc, pool)
            shared = perf_counter() - t

            def control():
                context, tokens, ids = CoherentBridge.select_context(model, q, enc, ranked, examples=examples)
                return context, tokens, [(cid,0,len(corpus.chunks[cid])) for cid in ids]
            stages = {"control": control, "relation": lambda: model.relation(q, enc, ranked, examples),
                      "operation": lambda: model.operation(q, ranked, examples)}
            names = list(stages)
            stages_measured = {k: timed(stages[k]) for k in names[i%3:] + names[:i%3]}
            def assemble(arm):
                op, op_time = stages_measured["operation"]
                uses_op = arm in ("operation","both")
                selected, selection_time = stages_measured["relation" if arm in ("relation","both") else "control"]
                if uses_op and op is not None:
                    selected, selection_time = op, 0
                assert selected is not None
                context, tokens, origins = selected
                prompt, fmt = timed(lambda: render_answer(d, context, q))
                assert tokens == len(encoding.encode(context, disallowed_special=())) <= CONFIG.max_context_tokens == 2800
                for cid,start,end in origins:
                    raw = corpus.chunks[cid]
                    assert cid in frozen and 0 <= start < end <= len(raw) and raw[start:end] in context
                timer = shared + selection_time + (op_time if uses_op else 0) + fmt
                return {**task(d,i,arm,prompt), "retrieval_time":timer, "sources":[x[0] for x in origins],
                        "context_tokens":tokens, "origins":origins}
            return {"question_index":i,"question":q,"expected_answer":item["answer"],"candidate_ids":frozen,
                    "operation_bound":stages_measured["operation"][0] is not None,
                    **{a:assemble(a) for a in ARMS}}
        measure(indices[0])
        return [measure(i) for i in indices]
    finally:
        engine.close()


def response_key(d, i, entry):
    return f"{d}:{i}:{entry['prompt_sha256']}"


def answer(panels, directory, seed=None):
    jobs, cached = {}, {}
    for d, rows in panels.items():
        archive = read_json(V8 / d / "predictions.json")
        for row in rows:
            i = row["question_index"]
            old = archive[i]
            assert (old["question"],old["expected_answer"]) == (row["question"],row["expected_answer"])
            for a in ARMS:
                pr = row[a]
                k = response_key(d,i,pr)
                assert sha(pr["prompt"]) == pr["prompt_sha256"]
                jobs[k] = dict(pr, task_id=k)
                if pr["prompt_sha256"] == old["prompt_sha256"]:
                    cached[k] = {field:old[field] for field in ("answer","model","response_model","finish_reason","prompt_sha256")}
    path = directory / "answer_checkpoint.json"
    seeded = {k:v for k,v in (seed or {}).items() if k in jobs}
    saved = read_json(path) if path.exists() else {}
    touched = dict(cached, **seeded, **saved)
    write_json(path, touched)
    print(directory.name, "unique prompts",len(jobs),"v8 reuse",len(cached),"other existing",len(touched)-len(cached),flush=True)
    result = generate(api_client(), list(jobs.values()), directory, 16)
    assert all(v["finish_reason"] == "stop" for v in result.values())
    write_json(directory / "counts.json", {"unique":len(jobs),"v8_reuse":len(cached),"new_unique":len(jobs)-len(cached)})
    return result


def main():
    import torch
    from threadpoolctl import threadpool_limits
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["probe","probe-answer","prepare","answer","score"])
    stage = p.parse_args().stage
    configure()
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", message=r"\[W036\].*")
    manifest = OUT / "manifest.json"
    if not manifest.exists():
        assert stage == "probe"
        write_json(manifest, protect())
    protected = read_json(manifest)
    verify_files(protected)
    smoke = OUT / "smoke"
    with threadpool_limits(1):
        if stage == "probe":
            rows = prepare("aalcr", PROBES)
            write_json(smoke / "prepared.json",rows)
            for row in rows:
                p = row["operation"]["prompt"].split(HEADING,1)[1].split("\n\n[Question]")[0]
                print(row["question_index"], row["operation_bound"], " ".join(p.split())[:1050], flush=True)
                assert row["operation_bound"]
                phrases = ["$83 million","$34 million","$114 million","$37 million","first quarter","second quarter"] if row["question_index"]==15 else ["35%","40% of them","Gen-Z or millennials","American consumers"]
                assert all(x in " ".join(p.split()) for x in phrases)
        elif stage == "probe-answer":
            rows = read_json(smoke / "prepared.json")
            answers = answer({"aalcr":rows},smoke)
            for row in rows:
                for a in ARMS:
                    print(row["question_index"],a,answers[response_key("aalcr",row["question_index"],row[a])]["answer"],flush=True)
        elif stage == "prepare":
            assert (smoke / "counts.json").exists()
            for d in DATASETS:
                path = OUT / d / "prepared.json"
                if not path.exists():
                    rows = prepare(d,range(100))
                    if d == "aalcr":
                        for pr in read_json(smoke / "prepared.json"):
                            assert all(pr[a]["prompt_sha256"] == rows[pr["question_index"]][a]["prompt_sha256"] for a in ("operation","both"))
                    write_json(path,rows)
                    print(d, "prepared", len(rows),"operation bound",sum(r["operation_bound"] for r in rows),flush=True)
        else:
            panels = {d:read_json(OUT / d / "prepared.json") for d in DATASETS}
            if stage == "answer":
                answer(panels,OUT,read_json(smoke / "answer_checkpoint.json"))
            else:
                from benchmark.score_bridge_child_relation import score
                score(panels,read_json(OUT / "answer_checkpoint.json"))
    verify_files(protected)


if __name__ == "__main__":
    main()
