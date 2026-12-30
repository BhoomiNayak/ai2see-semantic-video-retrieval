"""Require compatible visual evidence before accepting a ranked result."""
from itertools import combinations
import re
import numpy as np
from colors import VEHICLES
from evidence import torso

ALIASES = dict(bike='bicycle', cyclist='bicycle', bicyclist='bicycle',
               automobile='car', motorbike='motorcycle')
HUES = r'white|black|red|orange|yellow|green|blue|purple|pink'


def handoff(frame):
    """Reward two people reaching inward with nearby wrists, normalized by torso length."""
    best = 0.
    for a,b in combinations(frame,2):
        first,second = torso(a),torso(b)
        if not first or not second:
            continue
        left,right = first[0],second[0]
        if left[0] > right[0]:
            left,right,a,b = right,left,b,a
        scale = (first[2]+second[2])/2
        if right[0]-left[0] < scale or abs(left[1]-right[1]) > scale:
            continue
        for u in a[9:11]:
            for v in b[9:11]:
                reach = min(u[0]-left[0],right[0]-v[0])/scale
                gap = np.linalg.norm(u[:2]-v[:2])/scale
                best = max(best,min(u[2],v[2])*min(1.,reach)*max(0.,1.-gap))
    return best


def object_mask(text,meta):
    # A vehicle word modifying headwear describes its type, not a second object.
    head = re.search(r'\b(?:helmet|hat|cap|headgear)\b',text)
    words = re.findall(r'[a-z]+',text[:head.start()] if head else text)
    label = 'person' if head else None
    if not head:
        for j,word in enumerate(words):
            name = ALIASES.get(word,word)
            if name in VEHICLES:
                label,words = name,words[:j]
                break
    if label is None:
        return np.ones(len(meta['frames']),bool)
    modifiers = re.split(r'\b(?:wearing|with|in|near|on|beside)\b',' '.join(words))[-1]
    colors = re.findall(r'\b(?:'+HUES+r')\b',modifiers)
    if not colors:
        return np.array([any(b[0]==label for b in boxes) for boxes in meta['detections']])
    # Thin frames (e.g. cycles) occupy a smaller fraction of the detector box.
    minimum = .01 if label in ('bicycle','motorcycle') else .08
    return np.array([any(name==label and hist[colors[-1]]>=minimum for name,hist in frame)
                     for frame in meta['colors']])


def check(text,scores,meta,vectors,regions,people,encode,actions=None):
    text = text.lower().strip(' .?!')
    if re.search(r'\b(after|once|before)\b',text):
        return scores
    allowed = object_mask(text,meta)
    # Estimate the setting independently from the requested subject. Average
    # over time so one visually similar object cannot dominate the clip.
    places = re.findall(r'\b(?:in|inside|within|across|through) (?:the |an? )?([^,.;]+)',text)
    if places:
        place = re.split(r'\b(?:wearing|with|to the|beside|near|standing|walking|bending)\b',places[-1])[0].strip()
        if place and not re.search(r'\b(?:shirt|jacket|top|shoes|sunglasses|clothing|dress|pants|jeans|blue|red|black|white)\b',place):
            prompt = encode(['a photo of the '+place])[0]
            affinity = .5*(vectors @ prompt + regions.mean(axis=1) @ prompt)
            clips = np.array([v for v,t in meta['frames']])
            means = {v:affinity[clips==v].mean() for v in np.unique(clips)}
            allowed &= np.array([means[v] >= max(means.values())-.01 for v in clips])
    scores = np.where(allowed,scores,-np.inf)
    if re.search(r'\b(?:exchange|exchanging|handoff|handing|hands over|passing to)\b',text) and allowed.any():
        winner = meta['frames'][scores.argmax()][0]
        pair = actions["exchange"] if actions is not None else np.array([handoff(f) for f in people])
        pair = np.where([v==winner for v,_ in meta["frames"]],pair,0.)
        scores = np.where(pair>=.1, .25*(vectors @ encode([text])[0])+.75*pair, -np.inf)
        scores[~allowed] = -np.inf
    return scores
