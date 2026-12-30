# Agent log
- Instruction given to ChatGPT: build Stage 1 locally, search both clips for the five queries and show results before submission.
- Checks run by the agent: verified model file against the published checksum, launched search separately, checked normalization and timestamp membership, reviewed the five frames, and inspected neighboring frames for motion.
- Decision: report the ambiguity in Q05. The temporal experiment did not change the selected timestamp, so no accuracy gain is claimed. No manual timestamp overrides.
- Improve disappearance queries without fixed answers. Reviewed full-frame edges and nearby motion, reran all five queries and six synthetic tests. Kept detector-based filtering with reliable neighbors. The three-frame test alone missed a partial reentry.
