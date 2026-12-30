# Stage 2 | Four clips, thirteen queries

Before editing, I ran the submitted Stage 1 code (see baseline/commit.txt) on all four videos. The original results and visual hypotheses are in baseline/. The two contact sheets are paired by ID in comparison.jpg. The changed subset appears in changed.jpg. The selections below are manual visual judgments on the supplied examples, not independent test labels.

| Query | Frozen top frame | Revised top frame | Evidence |
|---|---|---|---|
| Q08 | V4 11 s | V3 20 s | Silver dispensers at the left side of the gym beside the bleachers |
| Q12 | V3 55 s | V3 43 s | Extended arm at the drinks instead of walking away |
| Q13 | V4 53.5 s | V4 9.5 s | Seated at 9 s and upright by 10 s, with the selected frame during the rise |

Q01 through Q07 and Q09 through Q11 were identical across all JSON fields. Manual matches went from 10/13 to 13/13. Q07 still warrants caution because the correct scene alone can retrieve a static object without recognizing it.

## What the experiments showed

1. The Stage 1 center crop largely excludes the gym table. Six overlapping square CLIP views recovered the left edge but still ranked a hallway table first for Q08. For supported object-location phrases, I combined the original cosine (35%) with the strongest regional mean of full-text and subject-only cosine (65%). When the description includes a landmark, its mean similarity over the six views gets half the final weight. This moved the answer into the gym. When scene and region agree on a clip, the original time and score are retained.
2. On reach and rise requests, I kept the best global clip and used YOLO11s-pose keypoints across it. The first weak pose bonus selected 40 s for Q12 and 9.5 s for Q13. Limiting pose reranking to the top quarter of semantic frames excluded both brief actions. Using all times in the winning clip recovered both. The final ranking weights are 25% CLIP and 75% capped pose evidence when the strongest evidence reaches 0.2. Low evidence falls back to CLIP. Scores are ranking values, not probabilities.
3. Reach evidence uses lateral wrist displacement scaled by torso length, arm straightness and joint confidence. Rise evidence uses upward hip and shoulder motion across neighboring samples with a preference for the middle of the change. Tests cover crop loss, recovery from a wrong clip, missing wrists, standing versus rising and preventing motion across clips.

## Cost and limitations

| Measurement | Frozen | Revised |
|---|---:|---:|
| Sampled frames at 2 fps | 480 | 480 |
| Index build | 53.61 s | 195.45 s |
| Index bytes | 2,151,618 | 9,032,180 |
| Median warm query | 11.13 ms | 25.17 ms |

Single runs on RTX 4050 Laptop, CUDA FP16. Timing excludes loading CLIP and downloading weights. The revised run includes detector setup, six extra CLIP views per frame and pose estimation. Pose matching at search took 158 ms and 147 ms on the two action queries. Caching action features could reduce this. Added weights from https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s-pose.pt via Ultralytics.

Tuned on these examples. Language patterns cover only some phrasings. Pose matching can confuse nearby people and does not prove hand contact or clothing identity. The action stage cannot recover if the initial clip is wrong. No query IDs, clip IDs, fixed image positions for particular objects or answer timestamps enter the ranking logic.
