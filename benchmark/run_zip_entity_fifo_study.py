"""Run the ZIP's BFS with its FIFO semantics and cheaper serial queue."""
from pathlib import Path
from queue import SimpleQueue
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark import run_zip_entity_study as study
from trag_tree import tree


def main():
    exact_run = study.RUN
    study.RUN = exact_run.parent / "zip_entity_fifo_study"
    original_identity = study.identity
    original_prepare = study.prepare
    original_generate = study.generate
    study.VERSION = "zip-entity-1-and-9-serial-fifo-v1"

    def identity():
        result = original_identity()
        result["sources"][str(Path(__file__).resolve().relative_to(ROOT))] = study.sha(Path(__file__))
        result["tree_queue"] = "queue.SimpleQueue"
        return result

    def prepare(dataset, examples, *, smoke):
        rows, indexes = original_prepare(dataset, examples, smoke=smoke)
        if smoke:
            exact = study.read_json(exact_run / f"smoke/{dataset}_prepared.json")
            expected = {row["task_id"]: row["prompt_sha256"] for row in exact["rows"]}
            assert len(expected) == len(rows)
            assert all(expected[row["task_id"]] == row["prompt_sha256"] for row in rows)
        return rows, indexes

    study.identity = identity
    study.prepare = prepare

    def generate(api, prepared, directory, workers):
        if directory.name != "smoke":
            return original_generate(api, prepared, directory, workers)
        verified = study.read_json(exact_run / "smoke/report.json")
        assert verified["passed"] and verified["model"] == api.model
        original_answers = study.read_json(exact_run / "smoke/answer_checkpoint.json")
        for row in prepared:
            original = original_answers[row["task_id"]]
            assert original["prompt_sha256"] == row["prompt_sha256"] and original["model"] == api.model
        print("Smoke: all 20 full Prompts equal the reference smoke with verified API answers.", flush=True)
        return original_answers

    study.generate = generate
    # EntityTree.bfs_search still walks each node until an exact entity hit
    # or tree exhaustion. A single-worker replay needs no locking Queue.
    tree.Queue = SimpleQueue
    warnings.filterwarnings("ignore", message=r"\[W036\] The component 'entity_ruler' does not have any patterns defined.")
    study.main()


if __name__ == "__main__":
    main()
