"""Validate persisted RAPTOR vectors and a bounded scalar/dense-matmul control."""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work/same_api_100/deps"))
import numpy as np


def main():
    report = {"passed": False, "numpy": np.__version__, "datasets": []}
    for dataset, expected in [("aalcr",30106),("medqa",162309)]:
        directory = ROOT / f"work/same_api_100/indexes/{dataset}/raptor"
        manifest = json.loads((directory / "manifest.json").read_text())
        assert manifest["complete"]
        rows = []
        for tree in manifest["trees"]:
            path = directory / tree["book"] / "vectors.npy"
            values = np.load(path,mmap_mode="r")
            assert len(values) == tree["all_nodes"]
            assert values.shape[1] == 384 and np.isfinite(values).all()
            rows.append({"source_file":tree["source_file"],"vectors":len(values),
                         "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"all_finite":True})
        report["datasets"].append({"dataset":dataset,"source_trees":len(rows),"raw_chunks_expected":expected,
                                   "vectors":sum(x["vectors"] for x in rows),"all_vectors_finite":True,"trees":rows})
    rng=np.random.default_rng(224)
    left=rng.normal(size=(300,10));right=rng.normal(size=(10,40))
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        actual=left @ right
    error=max(abs(actual[i,j]-sum(float(left[i,k])*float(right[k,j]) for k in range(10)))
              for i in range(10) for j in range(10))
    assert np.isfinite(actual).all() and error<1e-10
    report["bounded_matmul_control"]={"finite":True,"max_abs_error_scalar":error,
                                       "warnings":[str(w.message) for w in observed]}
    report["note"]="Finite persisted outputs checked explicitly. This environment can also warn on bounded matrix products whose results agree with scalar arithmetic; warnings alone were not treated as corrupt vectors."
    report["passed"]=True
    destination=ROOT / "work/same_api_100/raptor_numerical_audit.json"
    destination.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({"passed":True,"datasets":[{k:v for k,v in r.items() if k!='trees'} for r in report['datasets']],
                      "control_max_abs_error":error}))


if __name__ == "__main__":
    main()
