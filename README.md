# Stage 4 | Semantic video retrieval

[Results and failure analysis](REPORT.md) cover all 24 public requests. Rebuild
the index before searching. Stage 4 requires the action arrays in actions.npz.
No footage is needed at query time. The comparison uses the unchanged Stage 3
run in stage3_baseline/. See STAGE3.md and EXPERIMENTS.md for earlier work.

## Reproduce the timings

Run from the solution root with the same local model files and four videos.
Use a new, empty output directory for each build. In PowerShell, run

    New-Item -ItemType Directory measurements
    Copy-Item queries.json measurements
    python build_bench.py measurements videos
    python search_bench.py measurements

This writes build.json, benchmarks.json, answers.json and the raw repetitions
under measurements. For the baseline, use a separate checkout of the revision
in stage3_baseline/commit.txt with these two wrappers and the same 24-query file.
Each wrapper imports the implementation from the current working directory.
Keep the measurements folder local. To compare the two runs visually, use
the regular commands below in order.


## Setup and commands

Use Python 3.11 and a virtual environment. Install the PyTorch build appropriate for your platform, then run the commands below. The first run downloads OpenAI CLIP ViT-B/16 from Hugging Face. Model revision 57c216476eefef5ab752ec549e440a49ae4ae5f3. The local run used the same files in weights/ on an RTX 4050 Laptop (6 GB), PyTorch 2.5.1+cu121, CUDA FP16 inference and FP32 normalization. CPU uses FP32.

    python -m pip install -r requirements.txt
    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
    python verify.py
    python contact.py videos answers.json contact_sheet.jpg
    python -m unittest discover -v
    python compare.py

Supply MP4s named by clip ID. Search reads only the saved vectors, metadata, model and queries. Use the supplied four clips together. The comparison uses the included query IDs and frozen results. The two main commands also accept other paths, IDs and texts. Keep footage and model files out of Git. See CREDIT.txt and CREDIT_stage2.txt for MEVA attribution, including the source of the frames in the contact sheet.

## Historical Stage 2 comparison (at the Stage 2 commit)

The baseline folder contains the unchanged Stage 1 predictions on all four clips, full-frame contact sheet, commit ID and manual review. To reproduce the baseline, check out that revision in another folder and run the same index and search commands with the four clips and combined queries. Use a separate index folder for each revision. The Stage 2 CLI reads additional regional embeddings and pose information. Rebuild older indexes.

See EXPERIMENTS.md for results, costs and limitations. The earlier two-video measurements below describe the original checkpoint only.

## Stage 1 design

Decode sequentially with PyAV. At each half-second mark take the first available frame, using its presentation timestamp relative to the first displayed frame. This samples 240 of 3,600 source frames, enough for several views of multi-second actions. Sub-half-second events can be missed. Use --fps to change the rate. Standard CLIP center cropping can lose objects near either edge. The optional --pad index flag preserves the full view at lower effective detail.

For each query use an exact dot product over normalized vectors. Scores are cosine similarities, not probabilities. A 240 by 512 matrix takes 491,520 bytes before metadata and file headers. This scale needs no approximate search. Stage 1 always returns a single best frame.

## Initial baseline experiment (before object checks)

In a separate process, plain CLIP selected V2 at 56 s for Q05 (0.238518). To test whether the reference objects pulled the match away from the pedestrian, split trailing "after" clauses and find the highest similarity for each reference in each video. Score only frames later than the last such peak with the target clause. If no candidates remain anywhere, fall back to the target alone. This rule is applied by text structure, independently of query IDs. It still selected 56 s (target cosine 0.2406). The different texts make the two scores incomparable as accuracy measures.

At 55.5, 56 and 56.5 s the pedestrian moves left. The earlier foreground bus and cyclist have passed, but a bus is visible at the far right in the background. Review this result if absence anywhere is required. Peak order cannot prove absence or direction. A missing reference still has a peak. The default crop excludes the distant bus. A follow-up test would compare full-width views and explicit motion tracks. Q01 and Q04 independently select the same image. A close inspection shows the seated person on the colored bench near the rear window.

Indexing from decoder startup through writes took 36.92 s excluding model loading. The two index files total 501,385 bytes. One warm-up text preceded the five measured searches. Warm latency including tokenization, encoding, host transfer and ranking was 32.11, 20.82, 16.98, 16.25 and 48.35 ms respectively (median 20.82 ms). These are single-run measurements. No unseen-set accuracy is claimed.

References: Radford et al. (2021), https://proceedings.mlr.press/v139/radford21a.html and https://huggingface.co/openai/clip-vit-base-patch16 . Another candidate's public baseline was reviewed for comparison (https://github.com/jv906699/ai2see-video-retrieval/commit/697e72c6125c87637d6b01bb0e95ea6b0bc12150). Implementation written independently.


## Full-frame disappearance and motion checks

Indexing also runs Ultralytics YOLO11s on full frames (768 px inference size, confidence threshold 0.20). Weights come from https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt and detector inference runs offline. Normalized box centers, dimensions, class labels and confidences are stored alongside the CLIP embeddings. Rebuild indexes made with older code.

For supported trailing after/once disappearance clauses, require every named class to have appeared earlier in the same clip and to be undetected at the candidate and both neighboring samples. For directional requests, match the target to nearby, similarly sized boxes across these samples. Require displacement in the specified horizontal direction on both sides. Choose the highest target-clause cosine among eligible frames. If the parser or detections cannot establish a candidate, Stage 1 falls back to the CLIP baseline. Ordinary queries use their full text unchanged.

Limitations include imperfect detector recall, a finite vocabulary, nearest-neighbor association in crowds and camera motion. Non-detection is evidence, not proof of absence. Run python -m unittest test_temporal to check synthetic motion, reentry, missing references and clip boundaries.

## Final run

For motion, require at least 0.50 confidence across all three subject detections. Prefer candidates with a two-second margin from reference detections on both sides, relaxing to the three-sample rule when none qualify. These are general heuristics tuned on the supplied examples, not validated on unseen footage. A short buffer alone selected 48 s, where an incoming bus was partly visible. The wider buffer alone selected 46.5 s, where a sliver remained and the pedestrian had just emerged from behind a car. Requiring reliable adjacent detections as well selected 40.5 s. At 40, 40.5 and 41 s the normalized pedestrian center moved from x=0.949 to 0.932 to 0.913. Both references had appeared and left. Only one frame passed all constraints, so its cosine score played no role in choosing between candidates. Q01 through Q04 retained their previous timestamps.

240 frames at 2 FPS, batch 8, CUDA RTX 4050 Laptop. Index build 79.57 seconds including detector initialization and writes, excluding CLIP load and downloads. Saved index 1,216,246 bytes. Warm per-query latency in order (ms) 17.91, 15.64, 9.92, 12.70, 11.13. Median 12.70 ms. Timings fluctuate with system load.
