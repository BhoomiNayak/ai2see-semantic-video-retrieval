# Agent log
- Instruction given to ChatGPT: build Stage 1 locally, search both clips for the five queries and show results before submission.
- Checks run by the agent: verified model file against the published checksum, launched search separately, checked normalization and timestamp membership, reviewed the five frames, and inspected neighboring frames for motion.
- Decision: report the ambiguity in Q05. The temporal experiment did not change the selected timestamp, so no accuracy gain is claimed. No manual timestamp overrides.
- Improve disappearance queries without fixed answers. Reviewed full-frame edges and nearby motion, reran all five queries and six synthetic tests. Kept detector-based filtering with reliable neighbors. The three-frame test alone missed a partial reentry.

## Stage 2
- Request: investigate three misses without hardcoded answers and rerun all queries before publishing.
- Check: inspected the original gym and corridor clips at nearby timestamps. Read the baseline outputs separately from the inference process.
- Decision: preserve the full-scene index and add overlapping views for objects near frame edges. Test wrist displacement and hip/shoulder motion for actions where the correct scene ranked first but the time was wrong.
- Checked all 13 JSON records against the frozen run. Exactly three changed. Reviewed the changed frames and adjacent action frames. Discarded the top-quarter semantic filter because it removed short transitions. All 11 tests passed.

## Stage 3
- Request: reject unsupported matches and recover the two misplaced results without answer-specific branches.
- Check: compared the unchanged 20-query run against frames and neighboring moments, then checked every retained record and ran 15 automated tests.
- Decision: use independent object, color and scene checks and two-person wrist evidence. Keep temporal searches separate because disappearance requires an earlier object to be absent now.
