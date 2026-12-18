# Same-API, paired 100-question comparison

This is a new controlled study, saved separately from all historical baseline
and v4 releases. Every method answers exactly the same 100 questions in each
benchmark with the configured DeepSeek/Tatu API. AALCR uses all 100 questions;
MedQA uses a fixed seed-42 subset of the previous 1,000-question cohort. The
retrieval corpus is full: 30,106 AA chunks and 162,309 chunks from 18 textbooks.

Historical baseline code could not directly run this study: RAPTOR was absent,
and the required source-matched entity-relation CSVs were missing. Therefore the
new Tree/Graph baselines are explicit paper-defined reimplementations, not claims
to reproduce the historical numerical results. Source provenance and identities
are checked, and the old JSON result files and complete v4 release are hashed.

## Methods

- Naive: exact cosine top-3 raw chunks through FAISS IndexFlatIP. AA is restricted
  to its assigned document set before selecting top-k.
- RAPTOR: recursive UMAP/global-and-local soft Gaussian mixture clustering,
  BIC cluster-count selection, 0.1 membership threshold, seed 224, up to five
  summary layers, and collapsed retrieval across all levels. Each source file
  forms its own tree, with the shared prepared chunks as leaves. Summaries are
  clipped to 100 cl100k tokens; cluster input budget is 3,500 tokens. Integer
  membership tracking avoids the reference implementation's quadratic broadcast.
  Oversized original chunks are split into exact source windows (3,000 tokens,
  160-character overlap), keeping their original Chunk IDs and character spans;
  other leaves keep the shared prepared chunk boundaries. Source-coverage and
  termination guards include argmax membership for otherwise
  unassigned points and semantic bisection/token packing for degenerate clusters;
  guard counts are reported. Algorithm references: [official code](https://github.com/parthsarthi03/raptor),
  [paper](https://arxiv.org/abs/2401.18059).
- Tree: a source-edge spanning forest over entities extracted from the corpus;
  HNSW ANN entity entry and bounded three-hop parent/child expansion.
- Graph: the same source-supported typed relations, retained as a directed graph;
  HNSW entity entry and bounded three-hop traversal of incident edges. Tree and
  Graph share extraction and ANN parameters so their structural difference is
  explicit. Neither uses Bridge's summaries, Cuckoo filter, or entity weighting.
- Bridge: unchanged v4 forest, Cuckoo mapping and persisted contextual
  fingerprints. No tree-building API call is repeated.

Relations are independently extracted from up to ten original chunk/window
units at a time, with a 6,000-token input budget and up to 40 triples per call.
Chunks over 3,000 tokens are windowed without dropping source text; validation
requires the quoted evidence and entities to occur in the actual request window. Subject, object, source Chunk ID and literal supporting
quotation are validated. Answer keys and questions are never inputs to index
construction. Invalid relations are discarded and counted. This indexing work
uses the full corpus even though question evaluation is limited to 100 per set.

## Shared generation and timing

All five methods use the same API model, temperature 0, answer-thinking default,
concise final-answer contract, 8,192 output tokens with retries at 16,384/32,768,
and an 8,000-token context cap. Method-specific context types are preserved;
actual context-token counts are recorded, not assumed equal. MiniLM embeddings
are shared across methods. Only unchanged raw vectors are reused from v4.

The old 0.0603/0.3621 seconds were measured inside Bridge's core retrieval function
after initial query embedding, without prompt assembly or answer generation.
Historical Tree/Graph scripts also used different timer boundaries. These numbers
must not be interpreted as end-to-end API response latency or compared directly
with the historical table's seconds.

The new study uses `perf_counter` for query embedding, the complete retriever,
context/prompt assembly, API generation (including transport retry waits), and
end-to-end latency. Full retrieval includes the first three components. Live
measurements use eight query workers for every method; one-thread warm serial
retrieval replays are reported separately with mean, p50 and p95. All model/index
loading and prewarming are outside query timing for every method. Query answers
are never loaded from an API response cache.

## Run

Install missing FAISS/UMAP dependencies into `work/same_api_100/deps`, retaining
the NumPy/SciPy/sklearn versions in `constraints.txt`. The run report records all
resolved versions. Run with the existing Python 3.10 environment:

```bash
python benchmark/run_same_api_100.py --stage smoke --workers 2 --index-workers 8
python benchmark/run_same_api_study.py
```

Smoke evaluates two questions per dataset/method on partial-source functional
fixtures and is not used for the new main table. Full runs require a passing
all-method smoke report and resume only incomplete questions. New predictions
are stored in `benchmark/results/same_api_100`; reports, immutable sample
manifests and independent indexes are under `work/same_api_100`. Deliverables are
written to the project's `outputs/same-api-100` directory.

The source-windows-2 revision has 39 passing regression checks and a fresh
20-answer all-method smoke test. The study controller runs Naive/Bridge first,
then Tree/Graph using shared relation extraction, then RAPTOR with up to three
source trees in parallel. It saves progress, preserves cached successes and
retries failed phases without repeating completed answer calls. The same
8-worker live answer setting and 1-worker serial retrieval replay apply to all
methods. `publish_same_api_study.py` refuses to publish until all ten hundred-
question combinations and full source-index coverage pass its audit.
