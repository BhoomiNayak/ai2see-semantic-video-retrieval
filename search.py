import re
from temporal import constraints
from evidence import refine
from support import check
from sequence import ordered, recovery_target, rank_recovery
from time import perf_counter
import numpy as np
from main import read, save, unit, MODEL, REV


def search(args, model, proc):
    meta = read(args.index / "meta.json")
    rows = meta["frames"]
    vectors = np.load(args.index / "vectors.npy", allow_pickle=False)
    if (meta["model"], meta["revision"]) != (MODEL, REV) or len(rows) != len(vectors):
        raise ValueError("Index does not match encoder or metadata")
    regions = np.load(args.index / "regions.npy", allow_pickle=False)
    if len(regions) != len(rows):
        raise ValueError("Detail index is incomplete")
    if len(meta.get("colors",[])) != len(rows):
        raise ValueError("Rebuild the index with Stage 3 color evidence")
    with np.load(args.index/"actions.npz",allow_pickle=False) as store:
        actions = {k:store[k] for k in ("rise","reach","exchange","recovery")}
    if any(x.shape!=(len(rows),) for x in actions.values()):
        raise ValueError("Action features are misaligned")
    queries = read(args.queries)

    def encode(texts):
        tokens = proc(text=texts, return_tensors="pt", padding=True, truncation=True,
                      max_length=77).to(model.device)
        return unit(model.get_text_features(**tokens))

    encode(["warm up"])
    answers = []
    for q in queries:
        start = perf_counter()
        text = q["text"].strip()
        match = constraints(text, rows, meta["detections"])
        end_state = recovery_target(text)
        if end_state:
            scores = rank_recovery(text,end_state,actions["recovery"],vectors,encode)
        elif match is None:
            scores = rank(text, rows, vectors, encode)
            if re.search(r"\b(?:before|after)\b", text, re.I):
                scores = ordered(text,scores,meta)
        else:
            target, allowed = match
            print("Motion candidates:", int(allowed.sum()))
            scores = np.where(allowed, vectors @ encode([target])[0], -np.inf)
        scores = refine(text,scores,meta,regions,None,encode,actions)
        scores = check(text,scores,meta,vectors,regions,None,encode,actions)
        if not np.isfinite(scores).any():
            answers.append(dict(id=q["id"],status="NOT_FOUND"))
            print(q["id"], "NOT_FOUND", round((perf_counter()-start)*1000,2), "ms")
            continue
        i = int(scores.argmax())
        video, t = rows[i]
        answers.append(dict(id=q["id"], status="FOUND", video_id=video,
                            time_s=round(t, 6), score=round(float(scores[i]), 6)))
        print(q["id"], video, t, round(float(scores[i]),4), round((perf_counter()-start)*1000,2), "ms")
    save(args.out, answers)
def rank(text, rows, vectors, encode):
    # For a trailing "after" clause, find the strongest reference events in
    # each clip and search the later frames for the requested subject.
    parts = re.split(r"\s+after\s+", text, maxsplit=1, flags=re.I)
    if len(parts) == 1:
        return vectors @ encode([text])[0]
    refs = re.sub(r"\s+(?:is|are|has|have)\s+(?:gone|left|disappeared)[.!?]*$", "", parts[1], flags=re.I)
    anchors = re.split(r"\s+and\s+", refs, flags=re.I)
    sims = vectors @ encode([parts[0], *anchors]).T
    scores = sims[:,0].copy()
    clips = np.array([row[0] for row in rows])
    for clip in np.unique(clips):
        ids = np.flatnonzero(clips == clip)
        boundary = sims[ids,1:].argmax(axis=0).max()
        scores[ids[:boundary+1]] = -np.inf
    if re.search(r"\barriv\w*\b",parts[1],re.I):
        return scores
    return scores if np.isfinite(scores).any() else sims[:,0]
