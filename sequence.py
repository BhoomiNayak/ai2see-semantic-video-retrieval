"""Clip-local order constraints on detector, pose and semantic evidence."""
import re
import numpy as np
from temporal import direction_ok

ALIASES = {"cyclist":"bicycle","bicyclist":"bicycle","bike":"bicycle",
           "walker":"person","pedestrian":"person","man":"person","woman":"person"}


def appearance(rows, detections, target, reference):
    """Require the subject strictly before the first sighting of the reference."""
    first = {}
    eligible = np.zeros(len(rows),bool)
    for (clip,t),boxes in zip(rows,detections):
        if any(b[0]==reference for b in boxes):
            first.setdefault(clip,t)
    for i,((clip,t),boxes) in enumerate(zip(rows,detections)):
        eligible[i] = clip in first and t < first[clip] and any(b[0]==target for b in boxes)
    return eligible


def posture(p):
    # Nose, mid-shoulder, hip and ankle. Foreshortened torso plus a
    # lowered head distinguishes a deep bend from a seated upright pose.
    if p[0,2] < .4:
        return None
    points = []
    for j in (5,11,15):
        pair = p[j:j+2]
        valid = pair[pair[:,2] >= .35,:2]
        if not len(valid):
            return None
        points.append(valid.mean(axis=0))
    shoulder,hip,foot = points
    leg = foot[1]-hip[1]
    if leg <= 1:
        return None
    vertical = (hip[1]-shoulder[1])/leg
    tilt = (p[0,1]-shoulder[1])/leg
    return foot,leg,shoulder[1],vertical < .7 and tilt > .04,vertical > .55 and tilt < -.05


def recovery(rows,people):
    """Link a bend to a later upright pose by stationary feet and shoulder rise."""
    recent = []
    scores = np.zeros(len(rows))
    for i,((clip,t),frame) in enumerate(zip(rows,people)):
        if not i or clip != rows[i-1][0]:
            recent.clear()
        recent = [item for item in recent if t-item[0] <= 3]
        for p in frame:
            state = posture(p)
            if state is None:
                continue
            foot,leg,y,bent,upright = state
            if bent:
                recent.append((t,foot,y))
            if upright:
                for prev,anchor,old_y in recent:
                    distance = np.linalg.norm(foot-anchor)/leg
                    rise = (old_y-y)/leg
                    if prev < t and distance < .55 and rise > .35:
                        scores[i] = max(scores[i],min(1.,rise)*(1-distance))
    return scores


def recovery_target(text):
    text = text.lower()
    prefix = re.match(r"after\s+([^,]+),\s*(.+)",text)
    if prefix and re.search(r"\b(bend\w*|bent|stoop\w*|lean\w*)\b",prefix[1]) and re.search(
            r"\b(upright|stand\w*|stood|straighten\w*)\b",prefix[2]):
        return prefix[2]
    return None


def rank_recovery(text,target,action,vectors,encode):
    # Encode both clauses in a single batch. Favor the requested end state.
    context,end = encode([text,target]) @ vectors.T
    return np.where(action>0,.6*end+.2*context+.2*action,-np.inf)


def ordered(text,scores,meta):
    rows,boxes = meta["frames"],meta["detections"]
    text = text.lower()
    parts = re.split(r"\s+before\s+",text,maxsplit=1)
    if len(parts)==2 and re.search(r"\b(appear\w*|enter\w*|arriv\w*|shows up)\b",parts[1]):
        vocab = {b[0] for frame in boxes for b in frame} | {"person","bus","bicycle","car","truck","motorcycle"}
        def noun(phrase):
            words = re.findall("[a-z]+",phrase)
            return next((ALIASES.get(w,w) for w in words if ALIASES.get(w,w) in vocab),None)
        target,ref = map(noun,parts)
        if target and ref:
            return np.where(appearance(rows,boxes,target,ref),scores,-np.inf)

    # rank() has already excluded frames through the semantic anchor.
    # Check motion on both sides, and reject anchors in a different clip.
    after = re.split(r"\s+after\s+",text,maxsplit=1)
    if len(after)==2 and re.search(r"\barriv\w*\b",after[1]):
        move = re.search(r"\b(?:walk\w*|run\w*|mov\w*)\s+(left|right)\b",after[0])
        if move:
            sign = -1 if move[1]=="left" else 1
            allowed = np.zeros(len(rows),bool)
            for i in range(1,len(rows)-1):
                if rows[i-1][0]==rows[i+1][0] and np.isfinite(scores[i]):
                    allowed[i] = direction_ok(boxes[i-1:i+2],"person",sign)
            return np.where(allowed,scores,-np.inf)
    return scores
