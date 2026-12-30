"""Overlapping square views and COCO pose observations for retrieval."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def tiles(image):
    width, height = image.size
    size = min(min(width, height), max(round(.7 * min(width, height)), int(np.ceil(max(width,height)/3))))
    for y in (0, height-size):
        for x in (0, (width-size)//2, width-size):
            yield image.crop((x, y, x+size, y+size)).resize((224,224), Image.Resampling.BICUBIC)


class Details:
    def __init__(self):
        from ultralytics import YOLO
        path = Path("weights/yolo11s-pose.pt")
        if not path.exists():
            torch.hub.download_url_to_file("https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s-pose.pt", str(path))
        self.pose = YOLO(str(path))
        self.regions, self.people = [], []

    def add(self, images, model, proc):
        from main import unit
        crops = [tile for im in images for tile in tiles(im)]
        for i in range(0, len(crops), 16):
            pixels = proc(images=crops[i:i+16],return_tensors="pt").pixel_values
            self.regions.append(unit(model.get_image_features(pixel_values=pixels.to(model.device, dtype=model.dtype))))
        results = self.pose.predict(images, imgsz=960, device=str(model.device), conf=.25,
                                    half=model.device.type=="cuda", verbose=False)
        for result in results:
            points = result.keypoints.data.cpu().numpy()
            self.people.append([np.round(person, 2).tolist() for person in points])

    def write(self, folder):
        import json
        features = np.concatenate(self.regions)
        np.save(folder / "regions.npy", features.reshape(len(self.people),6,-1))
        (folder / "poses.json").write_text(json.dumps(self.people, separators=(',',':')))
