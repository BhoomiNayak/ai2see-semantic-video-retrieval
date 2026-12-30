"""Compact color evidence for vehicle bodies and the upper part of person boxes."""
import numpy as np

VEHICLES = ('bus', 'truck', 'car', 'bicycle', 'motorcycle', 'train', 'boat', 'airplane')


def palette(image):
    # PIL hue is circular in [0,255]. Keep neutral surfaces out of hue bins.
    hsv = np.asarray(image.resize((48,48)).convert('HSV'))
    h,s,v = hsv.transpose(2,0,1)
    vivid = (s >= 80) & (v >= 70)
    masks = dict(red=(h < 11) | (h >= 245), orange=(h >= 11)&(h < 28),
                 yellow=(h >= 28)&(h < 48), green=(h >= 48)&(h < 115),
                 blue=(h >= 115)&(h < 180), purple=(h >= 180)&(h < 218),
                 pink=(h >= 218)&(h < 245))
    masks = {k: m & vivid for k,m in masks.items()}
    masks.update(white=(s < 60)&(v >= 155), black=v < 65)
    return {k: round(float(m.mean()),4) for k,m in masks.items()}


def observe(image, boxes):
    width,height = image.size
    samples = []
    for label,conf,x,y,w,h in boxes:
        if label not in VEHICLES and label != 'person':
            continue
        top = y-h/2
        bottom = top+h*(.22 if label=='person' else 1)
        crop = image.crop((max(0,int((x-w/2)*width)), max(0,int(top*height)),
                           min(width,round((x+w/2)*width)), min(height,round(bottom*height))))
        if min(crop.size) >= 4:
            samples.append([label, palette(crop)])
    return samples
