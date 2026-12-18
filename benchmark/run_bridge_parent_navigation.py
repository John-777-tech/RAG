"""Frozen-pool parent ranking trial. Keep v7, its source index and baselines read-only."""

import argparse
import fcntl
from pathlib import Path
import re
import time
from unicodedata import normalize
import warnings

from benchmark.generation_benchmark_data import digest
from benchmark.run_bridge_coverage import CONFIG, DATASETS, GENERATION, OUTPUTS, ROOT, panel_path, subject, verify_files
from benchmark.run_bridge_evidence_groups import OUT as V7, task
from benchmark.run_bridge_fact_spans import api_client, baseline_record
from benchmark.run_generation_benchmarks import GenerationCorpus
from benchmark.run_zip_entity_study import generate
from benchmark.same_api_common import Corpus, aalcr_source_files, read_json, sha, write_json
from benchmark.verify_exact_bridge_recovery import configure
from rag_base.bridge_coverage import HEADING
from rag_base.bridge_evidence_groups import CoherentBridge, render_answer
from rag_base.bridge_parent_navigation import ParentNavigationBridge
from rag_base.exact_bridge_recovery import ExactBridgeRecovery


OUT = OUTPUTS / "bridge-parent-navigation-v8"
SMOKE = OUT / "smoke"
PROBES = (15, 93)


def baseline_prepared(dataset):
    if dataset in GENERATION:
        return ROOT / "work/generation_benchmarks_100" / dataset / "prepared.json"
    return ROOT / "work/raptor_collapsed_2000/full" / f"{dataset}_prepared.json"


def manifest():
    paths = [Path(__file__), ROOT / "rag_base/bridge_parent_navigation.py", ROOT / "rag_base/bridge_evidence_groups.py",
             ROOT / "rag_base/bridge_long_document.py", ROOT / "rag_base/bridge_native_generation.py",
             ROOT / "rag_base/bridge_coverage.py", V7 / "manifest.json", V7 / "pool_audit.json", V7 / "report.json"]
    paths.extend((OUTPUTS / "bridge-latest-main-table").glob("*.pdf"))
    for d in DATASETS:
        paths.extend([V7 / d / "prepared.json", V7 / d / "predictions.json", panel_path(d),
                      Path(baseline_record(d)["prediction_file"]), baseline_prepared(d)])
    return {str(p): digest(p) for p in paths}


def raw_prompt(dataset, query, ids, corpus, context):
    headers = [f"[Chunk C{i} | {Path(corpus.metadata[i]['source_file']).name}]\n{corpus.chunks[i]}" for i in ids]
    rest = context.removeprefix(HEADING)
    for j, block in enumerate(headers):
        if j:
            if rest.startswith("\n\n---\n\n"):
                rest = rest[len("\n\n---\n\n"):]
            else:
                assert rest.startswith("\n\n")
                rest = rest[2:]
        assert rest.startswith(block)
        rest = rest[len(block):]
    assert not rest
    return render_answer(dataset, context, query)


def prepare(dataset, indexes):
    import tiktoken

    prior = read_json(V7 / dataset / "prepared.json")
    panel = read_json(panel_path(dataset))
    corpus = GenerationCorpus(dataset) if dataset in GENERATION else Corpus(dataset)
    if dataset in GENERATION:
        corpus.load_vectors()
    corpus.warm_dense()
    engine = ExactBridgeRecovery(ROOT, dataset, corpus.v4_work, batch_size=2,
                                 entities_file=getattr(corpus, "entities_file", None))
    encoder = tiktoken.get_encoding("cl100k_base")
    try:
        model = ParentNavigationBridge(corpus, engine, encoder, CONFIG)

        def measure(index):
            item, previous = panel[index], prior[index]
            q = subject(item, dataset)
            assert previous["question_index"] == index and (q, item["answer"]) == (previous["question"], previous["expected_answer"])
            allowed = aalcr_source_files(item) if dataset == "aalcr" else None
            scope = f"{item['document_category']}/{item['document_set_id']}" if dataset == "aalcr" else ""
            start = time.perf_counter()
            enc = model.encode(q)
            pool = model.score_candidates(q, enc, scope, allowed)
            frozen = previous["candidate_ids"]
            replay = pool.ids != frozen
            if replay:
                pool = model.score_candidate_ids(enc, frozen, pool.bridge_ids.intersection(frozen), pool.bridge_fallback)
            shared = time.perf_counter() - start
            assert pool.ids == frozen and (not allowed or all(
                normalize("NFC", corpus.metadata[i]["source_file"]) in allowed for i in pool.ids))
            arms = {}
            for arm in (("v7", "v8") if index % 2 == 0 else ("v8", "v7")):
                begin = time.perf_counter()
                selector = CoherentBridge.select_context if arm == "v7" else ParentNavigationBridge.select_context
                context, tokens, ids = selector(model, q, enc, pool, examples=dataset in GENERATION)
                prompt = render_answer(dataset, context, q)
                elapsed = shared + time.perf_counter() - begin
                assert set(ids) <= set(frozen) and raw_prompt(dataset, q, ids, corpus, context) == prompt
                assert len(encoder.encode(context, disallowed_special=())) == tokens <= 2800
                arms[arm] = {**task(dataset, index, arm, prompt), "sources": ids, "context_tokens": tokens,
                             "retrieval_time": elapsed}
            return {"question_index": index, "question": q, "expected_answer": item["answer"], **arms,
                    "candidate_ids": frozen, "candidate_replayed": replay,
                    "parents": dict(zip(frozen, map(int, model.parent[frozen]))),
                    "v7_prompt_reproduced": arms["v7"]["prompt_sha256"] == previous["prompt_sha256"]}

        measure(indexes[0])
        return [measure(i) for i in indexes]
    finally:
        engine.close()


def smoke_evidence(rows):
    # Only the two predeclared diagnostic cases use case labels. Never pass these to retrieval.
    assertions = {15: {16178: ("first quarter", "$83 million", "$34 million", "0-1 megawatt"),
                       15877: ("second quarter", "$114 million", "$37 million", "0–1 megawatt")},
                  93: {17766: ("in 2022, 35%", "American consumers", "40% of them", "Gen-Z or millennials")}}
    results = {}
    for row in rows:
        index, entry = row["question_index"], row["v8"]
        evidence = entry["prompt"].partition(HEADING)[2].rpartition("\n\n[Question]\n")[0]
        blocks = {int(k): " ".join(s.split()) for k, s in re.findall(
            r"(?ms)^\[Chunk C(\d+) \| [^\n]+?\]\n(.*?)(?=^\[Chunk C|\Z)", evidence)}
        for cid, parts in assertions[index].items():
            assert cid in entry["sources"] and all(t in blocks[cid] for t in parts), (index, cid)
        results[str(index)] = {"chunk_ids": list(assertions[index]), "matched_phrases":
                               {str(k): list(v) for k, v in assertions[index].items()}, "prompt_sha256": entry["prompt_sha256"]}
    return results


def all_jobs(datasets):
    jobs = []
    for rows in datasets.values():
        for row in rows:
            jobs.append(row["v8"])
            if not row["v7_prompt_reproduced"] and row["v7"]["prompt_sha256"] != row["v8"]["prompt_sha256"]:
                jobs.append(row["v7"])
    return jobs


def main():
    import torch
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "probe-answer", "prepare", "answer", "score"))
    stage = parser.parse_args().stage
    configure()
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", message=r"\[W036\].*")
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as lock, threadpool_limits(1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protected = manifest()
        mpath = OUT / "manifest.json"
        if mpath.exists():
            assert read_json(mpath) == protected
        else:
            assert stage == "probe"
            write_json(mpath, protected)
        if stage == "probe":
            rows = prepare("aalcr", PROBES)
            evidence = smoke_evidence(rows)
            write_json(SMOKE / "prepared.json", rows)
            write_json(SMOKE / "evidence.json", evidence)
            print(evidence, flush=True)
        elif stage == "probe-answer":
            rows = read_json(SMOKE / "prepared.json")
            evidence = smoke_evidence(rows)
            answers = generate(api_client(), [r["v8"] for r in rows], SMOKE, 2)
            for r in rows:
                ans = answers[r["v8"]["task_id"]]
                assert ans["finish_reason"] == "stop" and ans["prompt_sha256"] == r["v8"]["prompt_sha256"]
                evidence[str(r["question_index"])]["answer"] = ans["answer"]
            write_json(SMOKE / "review.json", evidence)
            print(evidence, flush=True)
        elif stage == "prepare":
            checked = read_json(SMOKE / "review.json")
            for d in DATASETS:
                path = OUT / d / "prepared.json"
                if path.exists():
                    continue
                rows = prepare(d, range(100))
                if d == "aalcr":
                    for i in PROBES:
                        assert rows[i]["v8"]["prompt_sha256"] == checked[str(i)]["prompt_sha256"]
                write_json(path, rows)
                print(d, "v7 replay matches", sum(r["v7_prompt_reproduced"] for r in rows), flush=True)
        else:
            panels = {d: read_json(OUT / d / "prepared.json") for d in DATASETS}
            jobs = all_jobs(panels)
            if stage == "answer":
                if not (OUT / "answer_checkpoint.json").exists():
                    write_json(OUT / "answer_checkpoint.json", read_json(SMOKE / "answer_checkpoint.json"))
                generate(api_client(), jobs, OUT, 16)
            else:
                from benchmark.score_bridge_parent_navigation import score
                answers = read_json(OUT / "answer_checkpoint.json")
                assert set(answers) == {j["task_id"] for j in jobs}
                score(panels, answers)
        verify_files(protected)


if __name__ == "__main__":
    main()
