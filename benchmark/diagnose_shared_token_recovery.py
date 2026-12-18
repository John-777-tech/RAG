"""Read-only paired retrieval ablations; mixed policies are diagnostics only."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'work/same_api_100/deps'))
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')

from benchmark.run_shared_token_experiment import read, write, sha, evidence, protection

OUT = ROOT / 'work/shared_token_recovery'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--datasets', nargs='+', default=['aalcr', 'medqa'])
    args = parser.parse_args()
    assert 1 <= args.samples <= 100
    def deny(event, _):
        if event == 'socket.connect':
            raise RuntimeError('This diagnostic is local retrieval only')
    sys.addaudithook(deny)
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from benchmark.same_api_common import BridgeAdapter, PromptBuilder
    from rag_base import bridge_retrieval as br, bridge_query_fast as fast
    from rag_base.shared_token_context import SharedTokenEncoder, TOKEN_CONTEXT_POLICY, ROUTING
    from rag_base.shared_token_index import load_shared_signatures
    torch.set_num_threads(1)
    cfg = read(ROOT / 'work/v4_run/full_report.json')
    for key, value in cfg['bridge_config'].items():
        os.environ['BRIDGE_MAX_DEPTH' if key == 'max_hierarchy_depth' else 'BRIDGE_' + key.upper()] = str(int(value)) if isinstance(value, bool) else str(value)
    os.environ['BRIDGE_STRICT_PROVENANCE'] = '1'
    protected = protection()
    protected.update({str(p): sha(p) for p in (ROOT.parents[2] / 'outputs/bridge-shared-token').rglob('*') if p.is_file()})
    builder = PromptBuilder()
    report = {'passed': False, 'api_calls': 0, 'samples': args.samples,
              'mixed_representation_variants': ['query_only_DIAGNOSTIC', 'document_only_DIAGNOSTIC'],
              'note': 'Mixed variants isolate representation changes; never production algorithms or quality scores.',
              'protected_sha256': protected, 'datasets': []}
    for dataset in args.datasets:
        record = next(x for x in cfg['datasets'] if x['dataset'] == dataset)
        work = ROOT / Path(record['context_index']).parent
        engine = BridgeAdapter(SimpleNamespace(name=dataset, v4_work=work))
        records = br.get_bridge_record_cache(engine.db, engine.table)
        _, nodes = br._forest_node_maps(engine.forest)
        old_packed = fast.warm_fast_query_cache(engine.forest, nodes, records, engine.model, br._node_embedding)
        encoder = SharedTokenEncoder(engine.model)
        forest_path = ROOT / 'abstract_forest_cache' / ('abstract_forest_' + work.name + '_weighted-context-v4.pkl')
        identity = {'encoder': encoder.identity(), 'old_context_sha256': sha(work/'entity_context.sqlite'),
                    'forest_sha256': sha(forest_path), 'unit_batch': 16}
        signatures = load_shared_signatures(ROOT/'work/shared_token'/dataset/'entity_token_context.sqlite', identity)
        new_entities = {}
        same_sig = total_sig = changed_edges = total_edges = 0
        for entity, packed_entity in old_packed.entities.items():
            values = [signatures.get(int(pair), {}).get(entity, ()) for pair in packed_entity.pair_ids]
            width = max(1, max(map(len, values)))
            sigs = np.zeros((len(values), width), dtype=np.uint64)
            valid = np.zeros_like(sigs, dtype=bool)
            for i, row in enumerate(values):
                old = tuple(int(v) for v in packed_entity.signatures[i, packed_entity.valid[i]])
                assert len(row) == len(old), (entity, i)
                same_sig += sum(a == b for a, b in zip(old, row)); total_sig += len(row)
                total_edges += 1; changed_edges += old != tuple(row)
                sigs[i, :len(row)] = row; valid[i, :len(row)] = True
            new_entities[entity] = replace(packed_entity, signatures=sigs, valid=valid)
        new_packed = replace(old_packed, entities=new_entities, context_policy=TOKEN_CONTEXT_POLICY)
        variants = {'legacy': (old_packed, False, None),
                    'global_only': (old_packed, False, None),
                    'query_only_DIAGNOSTIC': (replace(old_packed, context_policy=TOKEN_CONTEXT_POLICY), True, None),
                    'document_only_DIAGNOSTIC': (replace(new_packed, context_policy=None), False, None),
                    'matched_no_routing': (new_packed, True, None),
                    'matched_routing': (new_packed, True, dict(ROUTING))}
        cache_key = (id(engine.forest), id(records), id(engine.model))
        examples = read(ROOT/f'work/same_api_100/full_{dataset}_100_manifest.json')[:args.samples]
        historical = {x['question']: x for x in read(ROOT/f'benchmark/results/same_api_100/{dataset}_bridge_100_same-api-100-v1.json')}
        latest = {x['question']: x for x in read(ROOT/f'work/shared_token/{dataset}_full_serial.json')}
        rows = []
        with threadpool_limits(limits=1):
            for i, item in enumerate(examples):
                query = item.get('prompt', item.get('question'))
                entities = br._recognize_entities(query, engine.nlp)
                bundle = encoder.encode_query(query, entities)
                old_vector = engine.model.encode([query], normalize_embeddings=True)[0]
                vector_equal = np.array_equal(old_vector, bundle.global_vector)
                scope = f"{item['document_category']}/{item['document_set_id']}" if dataset == 'aalcr' else None
                pair = {'question': query, 'vector_equal': vector_equal,
                        'vector_max_abs_difference': float(np.max(np.abs(old_vector-bundle.global_vector))), 'variants': {}}
                for variant, (packed, shared, routing) in variants.items():
                    fast._CACHE[cache_key] = packed
                    start = time.perf_counter()
                    result = br.retrieve_bridge_context(query=query, query_embedding=old_vector if variant=='legacy' else bundle.global_vector,
                        query_embedding_normalized=True, db=engine.db, table_name=engine.table, forest=engine.forest,
                        nlp=engine.nlp, embed_model=engine.model, k=3, subfolder_path=scope,
                        shared_context=bundle if shared else None, shared_routing=routing)
                    e = evidence(result); prompt, tokens = builder.build(query, e)
                    pair['variants'][variant] = {'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                        'search_and_prompt_time': time.perf_counter()-start, 'context_tokens': tokens,
                        'diagnostics': e.diagnostics, 'sources': e.sources}
                pair['legacy_matches_history'] = pair['variants']['legacy']['prompt_sha256'] == historical[query]['prompt_sha256']
                pair['new_matches_previous_run'] = pair['variants']['matched_routing']['prompt_sha256'] == latest[query]['prompt_sha256']
                rows.append(pair)
                if (i+1)%10 == 0:
                    print(json.dumps({'dataset':dataset,'diagnosed':i+1,'total':len(examples)}), flush=True)
        summary = {'dataset':dataset, 'samples':len(rows), 'global_vectors_exact':sum(x['vector_equal'] for x in rows),
            'global_vector_max_difference':max(x['vector_max_abs_difference'] for x in rows),
            'legacy_prompts_match_history':sum(x['legacy_matches_history'] for x in rows),
            'new_prompts_match_history':sum(x['new_matches_previous_run'] for x in rows),
            'offline_fingerprints':{'same':same_sig,'total':total_sig,'changed_entity_abstract_edges':changed_edges,'total_edges':total_edges},
            'variants':{}}
        for variant in variants:
            summary['variants'][variant] = {'same_prompt_as_legacy':sum(x['variants'][variant]['prompt_sha256']==x['variants']['legacy']['prompt_sha256'] for x in rows),
                'same_seeds_as_legacy':sum(x['variants'][variant]['diagnostics']['initial_abstract_ids']==x['variants']['legacy']['diagnostics']['initial_abstract_ids'] for x in rows),
                'same_top3_as_legacy':sum([s['chunk_id'] for s in x['variants'][variant]['sources']]==[s['chunk_id'] for s in x['variants']['legacy']['sources']] for x in rows),
                'fallback_count':sum(x['variants'][variant]['diagnostics']['used_fallback'] for x in rows),
                'mean_candidates':statistics.mean(x['variants'][variant]['diagnostics']['candidate_chunk_count'] for x in rows),
                'mean_prompt_tokens':statistics.mean(x['variants'][variant]['context_tokens'] for x in rows)}
        summary['routing_changed_prompts'] = sum(x['variants']['matched_routing']['prompt_sha256']!=x['variants']['matched_no_routing']['prompt_sha256'] for x in rows)
        write(OUT/f'{dataset}_ablation_{args.samples}_rows.json', rows)
        report['datasets'].append(summary); write(OUT/f'ablation_{args.samples}_report.json', report)
        print(json.dumps(summary), flush=True)
        engine.close()
    assert all(sha(path)==digest for path,digest in protected.items()), 'Historical file mutated'
    report.update(passed=True, protected_files_unchanged=True)
    write(OUT/f'ablation_{args.samples}_report.json', report)


if __name__ == '__main__':
    main()
