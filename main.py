import argparse
import json
import time
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPProcessor

MODEL = "openai/clip-vit-base-patch16"
REV = "57c216476eefef5ab752ec549e440a49ae4ae5f3"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sample(path, rate):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        origin = None
        tick = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError(f"Missing timestamp in {path}")
            if origin is None:
                origin = frame.pts
            seconds = float((frame.pts - origin) * frame.time_base)
            if seconds + 1e-8 >= tick / rate:
                yield seconds, frame.to_image()
                tick = int((seconds + 1e-8) * rate) + 1


def unit(x):
    return torch.nn.functional.normalize(x.float(), dim=-1).cpu().numpy()


def build(args, model, proc):
    if not 0 < args.fps <= 120:
        raise ValueError("Expected a sampling rate in (0,120]")
    import os
    os.environ["YOLO_OFFLINE"] = "true"
    weights = Path("weights/yolo11s.pt")
    if not weights.exists():
        weights.parent.mkdir(exist_ok=True)
        torch.hub.download_url_to_file("https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt", str(weights))
    from ultralytics import YOLO
    from ultralytics.utils import ONLINE
    if ONLINE:
        raise RuntimeError("Detector must run offline")
    start = time.perf_counter()
    detector = YOLO("weights/yolo11s.pt")
    from details import Details
    details = Details()
    from colors import observe
    colors = []
    detections = []
    rows, batch, blocks = [], [], []
    def flush():
        results = detector.predict(batch, imgsz=768, device=DEVICE, conf=0.2,
                                   half=DEVICE=="cuda", verbose=False)
        for result in results:
            boxes = result.boxes
            detections.append([[result.names[int(cls)], round(float(conf),4),
                                *[round(v,5) for v in box]]
                               for cls,conf,box in zip(boxes.cls.tolist(), boxes.conf.tolist(),
                                                      boxes.xywhn.tolist())])
        colors.extend(observe(im, boxes) for im,boxes in zip(batch, detections[-len(batch):]))
        views = [ImageOps.pad(im, (224,224), color=(123,117,104)) for im in batch] if args.pad else batch
        inputs = proc(images=views, return_tensors="pt").pixel_values.to(DEVICE, dtype=model.dtype)
        blocks.append(unit(model.get_image_features(pixel_values=inputs)))
        details.add(batch, model, proc)
        batch.clear()
        print("Indexed",len(rows),flush=True)

    for path in sorted(args.videos.iterdir()):
        if path.suffix.lower() != ".mp4":
            continue
        count = len(rows)
        for seconds, image in sample(path, args.fps):
            rows.append([path.stem, seconds])
            batch.append(image)
            if len(batch) == 8:
                flush()
        if count == len(rows):
            raise ValueError(f"No frames in {path}")
    if batch:
        flush()
    if not rows:
        raise ValueError("No MP4 frames found")
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "vectors.npy", np.concatenate(blocks))
    details.write(args.out)
    from evidence import pose_scores
    from support import handoff
    from sequence import recovery
    people = [[np.asarray(p) for p in frame] for frame in details.people]
    np.savez(args.out / "actions.npz",
             recovery=recovery(rows,people),
             reach=pose_scores("reach",rows,people,args.fps),
             rise=pose_scores("rise",rows,people,args.fps),
             exchange=np.array([handoff(frame) for frame in people]))
    meta = dict(model=MODEL, revision=REV, device=DEVICE, fps=args.fps, pad=args.pad, frames=rows, colors=colors, detections=detections, detector="yolo11s.pt")
    save(args.out / "meta.json", meta)
    print(len(rows), "frames", time.perf_counter()-start, "seconds",
          sum((args.out / n).stat().st_size for n in ["vectors.npy","meta.json","regions.npy","poses.json","actions.npz"]), "bytes")


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="action", required=True)
    idx = sub.add_parser("index")
    idx.add_argument("--videos", type=Path, required=True)
    idx.add_argument("--fps", type=float, default=2)
    idx.add_argument("--pad", action="store_true")
    query = sub.add_parser("search")
    query.add_argument("--index", type=Path, required=True)
    query.add_argument("--queries", type=Path, required=True)
    for cmd in [idx,query]:
        cmd.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    source = "weights" if Path("weights/pytorch_model.bin").exists() else MODEL
    opts = {} if source == "weights" else {"revision":REV}
    proc = CLIPProcessor.from_pretrained(source, **opts)
    model = CLIPModel.from_pretrained(source, **opts).eval()
    if DEVICE == "cuda":
        model.half()
    model.to(DEVICE)
    print(DEVICE, model.dtype, flush=True)
    if args.action == "index":
        build(args, model, proc)
    else:
        from search import search
        search(args, model, proc)


if __name__ == "__main__":
    main()
