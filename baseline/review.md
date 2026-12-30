# Frozen Stage 1 run on four clips

Source revision in commit.txt. Same CLI and default 2 FPS center crop. Queries concatenated in package order. Index and search ran in separate processes. The 480 rows cover 120 timestamps per clip. Indexing took 53.61 s and stored 2,151,618 bytes. Warm median search latency was 11.13 ms. Verification passed. Q01 through Q05 match the original JSON exactly.

Manual visual assessment only, with no evaluator labels. Q06 and Q07 contain the requested objects, although the hydrant is outside the CLIP center crop. Q09, Q10 and Q11 show the snack packets, position relative to chairs and bag interaction respectively. Q11 shoe color and hair are clearer in neighboring footage. Three misses shown in misses.jpg are enlarged inspection crops, not input to retrieval. Full returned frames are in contact_sheet.jpg.

- Q08 V4 11 s shows the snack table in the hallway. V3 44 s shows the requested silver dispensers. Most of the gym table lies at the left edge of the center crop. Prediction: overlapping views retaining the left edge should raise the gym's rank relative to the hallway.
- Q12 V3 55 s shows a person facing away. The reach is visible at 43 to 46 s. Test whether a local interaction view distinguishes the hand near the drinks.
- Q13 V4 53.5 s shows the person already upright. At 9 to 10 s the person rises. Compare adjacent poses to distinguish rising from standing.

Reference examples are for review only. No changes to the model, queries or rankings.
