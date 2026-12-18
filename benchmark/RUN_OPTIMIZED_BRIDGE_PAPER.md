# Optimized Bridge-RAG main-table run

This workflow runs only the optimized Bridge-RAG rows. It never invokes or
rewrites baseline result files.

Use Python 3.10 or newer, and compile the Cuckoo extension with the same Python
interpreter used for the experiment. The code patch archive replaces files in
the previously aligned Bridge-RAG source tree; it is not a separate environment
or a distribution of API keys, model weights, or the full textbook corpus.

1. Copy `.env.example` to `.env` and provide an authorized API key, base URL,
   and model/endpoint ID. Use the same generator family as the paper (Doubao
   Seed 1.6) when comparability matters.
2. Prepare and validate the official AA-LCR inputs and the English MedQA
   textbook corpus:

   ```bash
   python benchmark/prepare_paper_datasets.py
   ```

3. Run the real-API smoke test, then the full adaptive experiment:

   ```bash
   python benchmark/run_adaptive_bridge.py --stage smoke
   python benchmark/run_adaptive_bridge.py --stage full
   ```

The main experiment uses one shared tree index per dataset and adaptive query
traversal, with a maximum traversal depth of 3. Depth 1/2/3 are not three main
indexes. The earlier `run_optimized_bridge_paper.py` remains available for a
depth-cap sweep/ablation; it is not the current adaptive main-table command.

The adaptive runner uses deterministic sample seed 42, samples 100 AA-LCR
questions and 1,000 MedQA questions, resumes only incomplete/error checkpoints,
and writes under `benchmark/results/bridge_v4/`. Each generated
summary is cached separately in `work/v4_run/summary_cache/`. Upper-level
summaries target 180 words; failed or truncated model output never becomes an
extractive fallback. Answer truncations are retried with larger output budgets
(8,192 initially, up to 32,768), without rerunning successful questions.
Summary requests share a process-wide pacer (default `BRIDGE_API_RPM=540`) and
bounded backoff for transient API errors. This leaves headroom below the observed
provider quota of 625 requests/minute; concurrency does not bypass the rate cap.

The current index is `bridge-rag-v4-entity-context`; query checkpoints use
`adaptive-context-v4`. Source-only entity importance is computed before leaf
summarization and passed as numeric priorities to both leaf and parent prompts.
The multiplicative TF/IDF/position score suppresses ubiquitous entities; the old
additive formula could not prune even one-occurrence links at threshold 0.18.

Each entity/abstract link stores one or two bounded, entity-containing context
windows and their 32-bit LSH signatures in a persistent SQLite sidecar. Window
construction uses the abstract's own entity-containing window first; when a summary omits a
source entity, its covered original chunk supplies the local window. Each window
records an Abstract or Chunk origin ID and character offsets. Reload
requires a complete matching index. The native Cuckoo lookup supplies candidates;
Python compares the persisted local-context signatures with query-context
signatures. The semantic sidecar is separate from the native bucket fingerprint.
All three prompt layers include source file and stable source/abstract/chunk IDs.

Depth is measured from the matched abstract, not from the root. Short exact facts
use 0 expansion steps, other detail questions usually 1, relational questions 2,
and explicit multi-hop questions up to 3. Clinical detail questions use up to
1 upward/2 downward steps; global questions use up to 3 upward steps. This is a
rule classifier, followed by per-layer similarity stopping (floor 0.18 and a
maximum drop of 0.12). Root/leaf boundaries may stop earlier. The per-query trace
records planned and actual depths. Upward summaries provide background without
automatically adding all ancestor-covered chunks. The factual candidate budget is
2,048 chunks, ranked only inside admitted abstract coverage.

The answer contract now requests one concise `**Answer:**` line, consistent with
the existing evaluator. The four-question-per-dataset smoke test also runs the old
answer contract on identical retrieved evidence; this is a paired diagnostic,
not proof of a component's causal benefit. Smoke inputs use question-keyword-selected
source excerpts without looking at gold answers; their metrics are functional checks,
not representative benchmark estimates. Answer format and traversal corrections
are explicitly recorded alongside the three requested refinements. Formal scores
must not be attributed solely to one component without controlled ablations.
Raw embeddings and source-bounded adaptive groups may be copied read-only from
prior Ours when their MiniLM/window policies match. Weighted summaries, tree
summaries and entity-context links are regenerated in new versioned caches.
Historical baseline files and the previous published release remain unchanged.

4. Replace only the Bridge-RAG rows in a manuscript copy:

   ```bash
   python benchmark/update_paper_main_table.py \
     --summary benchmark/results/bridge_v4/optimized_bridge_metrics.json \
     --manuscript path/to/acl_latex.tex \
     --output-table path/to/main_table_optimized.tex
   ```

The updater first asserts every published baseline number. It requires both
adaptive result rows (one for each dataset), preserves all baseline values,
and recomputes bold formatting. The original result files are also verified
with SHA-256 fingerprints. The publication helper refuses partial results:

```bash
python benchmark/audit_v4_experiment.py
python benchmark/compare_bridge_releases.py
python benchmark/publish_adaptive_results.py \
  --summary benchmark/results/bridge_v4/optimized_bridge_metrics.json \
  --output-dir ../../../outputs/bridge-rag-v4
```

The helper needs reportlab and uses the configured output directory for TeX,
PDF, metrics, predictions, and sample manifests. Record the generator and
hardware conditions explicitly when the new run differs from the paper.

Timing scope: the recorded Ours retrieval time covers `retrieve_bridge_context`
after the initial query embedding. It includes entity-context filtering and tree
traversal, but excludes initial query embedding, prompt assembly, index loading/
warmup, and LLM answer generation. This matches the previous adaptive Ours timer;
it is not end-to-end latency. `index_seconds` measures the current process's index
load/build/resume work and must not be presented as total cold-build cost.
