"""Reuse the checked PDF layouts, directing all output to a separate release.

Templates are adapted in memory; the historical publishing scripts, baseline
data and previously delivered PDFs remain untouched.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def render(template, replacements):
    path = ROOT / "benchmark" / template
    source = path.read_text()
    for before, after in replacements:
        assert before in source, f"Missing template fragment: {before}"
        source = source.replace(before, after)
    namespace = {"__name__": "__main__", "__file__": str(path)}
    exec(compile(source, str(path), "exec"), namespace)


def main():
    render("publish_bridge_cache_fix.py", [
        ('PROJECT / "outputs/bridge-cache-fix"', 'PROJECT / "outputs/bridge-fast-query"'),
        ("main_table_same_api_cache_fix", "main_table_same_api_fast_query"),
        ("cache-fix", "exact-lazy search"),
        ("Before/after retrieval diagnostics and full Prompts matched", "Before/after selected abstracts, traversal, sources and full Prompts matched"),
        ("only Ours retrieval time is replaced by the validated exact-lazy search replay.",
         "Ours retrieval time is updated after deploying Query-vector reuse, exact lazy context gates and packed scoring with the same float32 model weights."),
        ("All answer-quality scores and baseline timings are retained", "Answer-quality scores and baseline timings are retained"),
    ])
    render("publish_updated_comparison.py", [
        ('PROJECT / "outputs/bridge-rag-updated-comparison"', 'PROJECT / "outputs/bridge-fast-query/report"'),
        ('PROJECT / "outputs/bridge-cache-fix"', 'PROJECT / "outputs/bridge-fast-query"'),
        ("main_table_same_api_cache_fix.pdf", "main_table_same_api_fast_query.pdf"),
        ("bridge_rag_results_and_timing_updated.pdf", "bridge_rag_results_and_timing_fast_query.pdf"),
        ("cache-fix", "exact-lazy search"),
        ("Separate diagnostic only: Query-vector reuse is NOT deployed and is NOT used in Tables 1-2.",
         "Production update: Query-vector reuse + exact lazy context gates + packed scoring, using the existing source index."),
        ('"Control (ms)", "Reuse trial (ms)"', '"Before (ms)", "After (ms)"'),
        ('p = probes[dataset]', 'p = fixes[dataset]'),
        ('p["reuse_identical_prompts"] == p["reuse_identical_diagnostics"]', 'p["identical_prompts"] == p["identical_diagnostics"]'),
        ('"In-memory diagnostic"', '"Production, paired replay"'),
        ("p['normal']['total']", "p['before']['total']"),
        ("p['reuse']['total']", "p['after']['total']"),
        ("The probe used a separate run; MedQA's small difference may reflect timing variation. No new answer API calls were made.",
         "Before/after values above are paired replays in one session. Loading, tree construction and answer generation are excluded; no answer API calls."),
        ('"probe_not_in_main_table": True', '"production_optimization_in_main_table": True'),
    ])


if __name__ == "__main__":
    main()
