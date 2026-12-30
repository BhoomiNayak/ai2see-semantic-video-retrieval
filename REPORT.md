# Repeated search over four videos

Manual review of 24 public queries improved from 23 to 24 correct decisions.
Twenty hits and four rejections. Only Q23 changed. These are development
examples. The results do not estimate accuracy on unseen clips.

## Failure analysis

1. Q23, V4 at 27 s. The customer is still bent over. The original parser
   recognized a trailing after clause and treated a leading one as plain text.
   In a bend-then-upright request we now check for a low head and shortened
   vertical torso, followed within three seconds of the last bent sample by
   higher shoulders and an upright head near the same foot position. At 36.5 s
   the customer is upright with the shoulder bag. Ranking weights are 60%
   target text, 20% full text and 20% recovery evidence. A moving subject or
   hidden feet may break the association. The bag itself is not tracked.
2. Q19, V4 at 34.5 s. The older Stage 2 single-arm rule picked a bend, missing
   the exchange. At 51.5 s both people reach across the table. Stage 3 fixed
   this with paired wrists. We retained that evidence because dropping it
   for speed would risk this failure again. The cached and direct scores
   match exactly. Median query time fell from 155.99 to 29.35 ms.

Q22 keeps V2 at 18 s. The bus overlaps the lift before the cyclist enters.
For supported appearance clauses the target must be detected before the
first reference detection in the same clip. Detector misses can shift that
boundary. Q24 keeps V3 at 55 s. The person in light blue is at the table by
43 s. We require consistent leftward displacement across adjacent samples
after the reference clause's per-clip similarity peak. That peak is a proxy
for arrival. Appearance and destination still rely on CLIP.

## Performance

| Metric | Stage 3 | Stage 4 |
|---|---:|---:|
| Frames | 480 | 480 |
| Build including detector setup | 193.59 s | 388.42 s |
| Index bytes | 10,629,280 | 10,645,640 |
| Cold through first answer | 12.35 s | 12.23 s |
| Warm median | 29.69 ms | 20.82 ms |
| Warm p95 | 122.68 ms | 47.33 ms |

Same RTX 4050 Laptop, FP16, local weights, videos, query order, 2 fps,
full-frame policy and six crops. Build includes feature extraction and writes,
excluding CLIP startup. Cold time starts at script entry with imports and
model loading. OS caches were not cleared. After the built-in text warm-up
and one full pass, we timed three passes (72 queries) with CUDA synchronized
at both boundaries. Text encoding, ranking and evidence checks are included.
Model and index stay in memory. No query or result caching. All passes agreed.

The proposed pose cache initially omitted recovery. Q23 took 71.53 ms in that
trial, so we indexed recovery too and batched both prompts (17.44 ms final).
Four arrays add 16,360 bytes. All original index files are byte-identical.
The stronger checks cost extra time on Q22-Q24. Build times varied substantially
(132.94 s intermediate). The entire build increase cannot be attributed to
the cache. A repeat of Stage 3 search on its saved index immediately after
Stage 4 measured 28.64 ms median and 134.60 ms p95.

Run python pose_bench.py index for the separate CPU comparison in
pose_timings.json. Five repetitions compare full-collection recomputation
with copying resident arrays after an equality check. This isolates feature
work, excluding model and I/O. The actual old exchange search evaluated only
the winning clip, so use the end-to-end table for query latency.
