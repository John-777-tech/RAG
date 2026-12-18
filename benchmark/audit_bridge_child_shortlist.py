"""Trace reference-bearing words through the MedQA shortlist after prompts are frozen."""
import numpy as np
import tiktoken
import torch
from threadpoolctl import threadpool_limits

from benchmark.run_bridge_child_relation import (
    CONFIG, OUT, ROOT, V8, ChildRelationBridge, Corpus, ExactBridgeRecovery, configure,
    read_json, render_answer, sha, write_json,
)
from rag_base.bridge_coverage import terms


def main():
    configure()
    ids = read_json(V8/"loss_audit.json")["medqa"]["more_reference_terms_available_in_pool"]
    rows = read_json(OUT/"medqa/prepared.json")
    corpus = Corpus("medqa")
    corpus.warm_dense()
    engine = ExactBridgeRecovery(ROOT,"medqa",corpus.v4_work,batch_size=2)
    traces = []
    try:
        model = ChildRelationBridge(corpus,engine,tiktoken.get_encoding("cl100k_base"),CONFIG)
        for i in ids:
            r=rows[i]
            q=r["question"]
            enc=model.encode(q)
            pool=model.score_candidates(q,enc,"",None)
            frozen=r["candidate_ids"]
            if pool.ids != frozen:
                pool=model.score_candidate_ids(enc,frozen,pool.bridge_ids.intersection(frozen),pool.bridge_fallback)
            ranked=model.rank_with_parents(enc,pool)
            order=np.argsort(-ranked.relevance,kind="stable")
            shortlist=[frozen[j] for j in dict.fromkeys([*order[:12],*np.argmax(ranked.support,axis=0)])]
            context,_,origins=model.relation(q,enc,ranked,False)
            matches=sha(render_answer("medqa",context,q)) == r["relation"]["prompt_sha256"]
            if matches:
                assert tuple(map(tuple,r["relation"]["origins"]))==tuple(origins)
            target=terms(r["expected_answer"])-terms(q)
            def hits(sources):
                return sorted(set().union(*(target & terms(corpus.chunks[cid]) for cid in sources)))
            traces.append({"i":i,"candidate_ids":frozen,"shortlist":shortlist,"source_ids":r["relation"]["sources"],
                "exact_replay":matches,"terms_in_pool":hits(frozen),"terms_in_shortlist":hits(shortlist),
                "terms_in_selected_chunks":hits(r["relation"]["sources"]),
                "terms_in_selected_spans":sorted(set().union(*(target & terms(corpus.chunks[c][s:e]) for c,s,e in r["relation"]["origins"])))})
        write_json(OUT/"medqa_16_shortlist.json",traces)
        print("MedQA 16 exact replays",sum(x["exact_replay"] for x in traces),flush=True)
    finally:
        engine.close()


if __name__=="__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        main()
