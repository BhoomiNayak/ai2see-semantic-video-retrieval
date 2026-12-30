"""Isolate CPU pose cost from GPU and model-loading variability."""
from pathlib import Path
import json
from time import perf_counter
import numpy as np
from evidence import pose_scores
from sequence import recovery
from support import handoff


def measure(folder):
    meta = json.loads((folder/'meta.json').read_text())
    rows = meta['frames']
    people = [[np.asarray(p) for p in f] for f in json.loads((folder/'poses.json').read_text())]
    with np.load(folder/'actions.npz',allow_pickle=False) as archive:
        cache = {key:archive[key] for key in archive.files}
    direct = dict(reach=lambda: pose_scores('reach',rows,people,meta['fps']),
                  rise=lambda: pose_scores('rise',rows,people,meta['fps']),
                  recovery=lambda: recovery(rows,people),
                  exchange=lambda: np.array([handoff(f) for f in people]))
    report = {}
    for name,compute in direct.items():
        np.testing.assert_array_equal(compute(),cache[name])
        samples = []
        for _ in range(5):
            t0 = perf_counter()
            expected = compute()
            t1 = perf_counter()
            actual = cache[name].copy()
            t2 = perf_counter()
            np.testing.assert_array_equal(expected,actual)
            samples.append([(t1-t0)*1000,(t2-t1)*1000])
        a,b = np.median(samples,axis=0)
        report[name] = dict(recompute_ms=a, cached_copy_ms=b)
    return report


if __name__ == '__main__':
    import sys
    print(json.dumps(measure(Path(sys.argv[1])),indent=2))
