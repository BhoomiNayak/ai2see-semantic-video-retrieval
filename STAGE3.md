# Stage 3 evaluation

The unchanged Stage 2 run returned 20 hits. Visual review found 14 matching
moments, two misplaced hits and four requests without evidence. Stage 3 kept
all 14 correct records identical, recovered both misplaced hits and rejected
all four absent requests. No genuine request was rejected. These are manual
judgments on the supplied examples. See comparison.jpg for every pair.

| Query | Stage 2 | Stage 3 | Evidence |
|---|---|---|---|
| Q01-Q13 | 13 matching frames | Identical | See EXPERIMENTS.md and the paired frames |
| Q14 | V3 45 s | NOT_FOUND | Bicycle detections occur outdoors, outside the gym |
| Q15 | V4 31.5 s | V1 28.5 s | The pole sign stands at the left wall of the waiting room |
| Q16 | V2 15.5 s | NOT_FOUND | Passing bus is white with blue markings |
| Q17 | V1 59 s | Identical | Light bag on the bench beside the seated person |
| Q18 | V4 28.5 s | NOT_FOUND | No bright yellow headgear visible in the hallway |
| Q19 | V4 34.5 s | V4 51.5 s | Customer bends down at the first time. Both reach across the table at the second |
| Q20 | V2 35.5 s | NOT_FOUND | The bicycle is outdoors. No red bicycle by the waiting room bench |

## Decision rule and calibration

Q05 was correct at 0.1783 while Q16 was wrong at 0.2768. A single minimum
similarity would lose good results. Instead, keep the previous ranking within
the intersection of supported visual constraints. An empty intersection yields
NOT_FOUND. No query ID, video ID, answer table or timestamp is used by search.

- For a parsed place, compare CLIP text to the average of global and mean tile
  embeddings, averaged over each clip. Keep clips within 0.01 cosine of the
  strongest setting to allow close alternatives. This assumes a stable camera.
- Require a detector box for supported vehicles. For color modifiers, check
  HSV pixel fractions inside each box. Require 8% to ignore small background
  patches, or 1% for the thin structure of two-wheelers. For headwear use the
  upper 22% of a person box as a rough head region. This is a color proxy and
  cannot establish that a hat is a helmet. Background colors can leak in.
- For exchanges in the winning scene, use the weaker inward reach of two
  people, discounted by wrist separation and joint confidence. Distances use
  torso lengths. Discard scores below 0.1 to suppress weak incidental reaches.
  Rank by 75% paired pose and 25% full-text cosine. A close pair can still be
  unrelated. Occlusion can hide real exchanges. Scores are ranking values.
- Temporal clauses retain the existing sequence logic. Unsupported concepts
  fall back to semantic ranking and can still produce false hits.

These thresholds are engineering heuristics fixed before the first combined
run. All supplied examples were inspected before implementation. Q14-Q20
informed the design and Q01-Q13 were regression checks on earlier development
examples. There is no blind accuracy estimate. Separate synthetic tests cover
unrelated colors, head versus shirt, disjoint object and place evidence, and
one-sided reaches. Run python -m unittest discover -v to reproduce them.
