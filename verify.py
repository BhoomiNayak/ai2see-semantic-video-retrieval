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
    assert set(a) == {"id","status","video_id","time_s","score"}
    assert a["status"] == "FOUND"
    assert any(v == a["video_id"] and abs(t-a["time_s"]) < 1e-6 for v,t in rows)
    assert np.isfinite(a["score"])
print("Passed: normalization, row count, IDs, output schema, and timestamp membership.")
