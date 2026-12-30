import json
from pathlib import Path
import numpy as np

def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))

rows = load("index/meta.json")["frames"]
x = np.load("index/vectors.npy")
assert len(rows) == len(x)
assert np.allclose(np.linalg.norm(x, axis=1),1,atol=1e-5)
queries = load("queries.json")
answers = load("answers.json")
assert [a["id"] for a in answers] == [q["id"] for q in queries]
for a in answers:
    if a["status"] == "NOT_FOUND":
        assert set(a) == {"id","status"}
        continue
    assert set(a) == {"id","status","video_id","time_s","score"}
    assert a["status"] == "FOUND"
    assert any(v == a["video_id"] and abs(t-a["time_s"]) < 1e-6 for v,t in rows)
    assert np.isfinite(a["score"])
print("Passed: normalization, row count, IDs, output schema, and timestamp membership.")

# Validate the alignment of detail features with the scene index.
regions = np.load("index/regions.npy", mmap_mode="r")
poses = load("index/poses.json")
assert regions.shape == (len(rows), 6, x.shape[1])
assert len(poses) == len(rows)
assert np.allclose(np.linalg.norm(regions,axis=2),1,atol=1e-5)
assert all(np.asarray(p).shape == (17,3) for frame in poses for p in frame)
print("Passed: per-frame tile embeddings and COCO keypoint dimensions.")

# Check each cached value against the original frame-wise computation.
from evidence import pose_scores
from support import handoff
from sequence import recovery
meta = load('index/meta.json')
people = [[np.asarray(p) for p in frame] for frame in poses]
with np.load('index/actions.npz',allow_pickle=False) as actions:
    np.testing.assert_array_equal(actions["recovery"],recovery(rows,people))
    for kind in ('rise','reach'):
        np.testing.assert_array_equal(actions[kind],pose_scores(kind,rows,people,meta['fps']))
    np.testing.assert_array_equal(actions['exchange'],[handoff(frame) for frame in people])
print("Passed: all cached actions match direct computation.")
