"""Apply visible-object and horizontal motion constraints to disappearance queries."""
import re
import numpy as np


def direction_ok(window, subject, sign):
    # Match nearby boxes in adjacent samples, rejecting occlusions and large jumps.
    for name, confidence, x, y, w, h in window[1]:
        if name != subject or confidence < .5 or x-w/2 < .002 or x+w/2 > .998:
            continue
        for side, neighbors in [(-1, window[0]), (1, window[2])]:
            matches = [(abs(cx-x)+abs(cy-y), cx) for label, neighbor_conf, cx, cy, _, height in neighbors
                       if label == subject and neighbor_conf >= .5 and abs(cy-y) < h*.35 and .65*h < height < 1.5*h
                       and abs(cx-x) < 2*h]
            if not matches or (min(matches)[1]-x)*side*sign <= .03*w:
                break
        else:
            return True
    return False


def constraints(text, rows, detections):
    parts = re.split(r"\s+(?:after|once)\s+", text.lower(), maxsplit=1)
    if len(parts) != 2:
        return None
    clause = re.fullmatch(r"(.+?)\s+(?:(?:is|are|has|have)\s+)?(?:gone|left|disappeared|out of view)[.!?]*", parts[1])
    if not clause:
        return None
    aliases = {"pedestrian":"person", "man":"person", "woman":"person", "bike":"bicycle"}
    labels = {b[0] for frame in detections for b in frame}
    def label(phrase):
        words = re.findall(r"[a-z]+", phrase)
        return next((aliases.get(w,w) for w in words if aliases.get(w,w) in labels), None)

    refs = {label(p) for p in re.split(r"\s+and\s+|,", clause[1])}
    subject = label(parts[0])
    if None in refs or not subject:
        return None
    sign = -1 if re.search(r"\bleft(?:ward)?\b",parts[0]) else int(bool(re.search(r"\bright(?:ward)?\b",parts[0])))
    eligible = np.zeros(len(rows), dtype=bool)
    seen = set()
    visible = [{b[0] for b in frame} for frame in detections]
    for i,(clip,t) in enumerate(rows):
        if i == 0 or rows[i-1][0] != clip:
            seen.clear()
            continue
        seen.update(visible[i-1])
        if i+1 == len(rows) or rows[i+1][0] != clip or not refs <= seen:
            continue
        if any(refs & names for names in visible[i-1:i+2]) or subject not in visible[i]:
            continue
        if not sign or direction_ok(detections[i-1:i+2],subject,sign):
            eligible[i] = True
    # A partly visible object can be missed on entry/exit. Prefer a clean
    # two-second margin on either side, relaxing for short events.
    if not eligible.any():
        return None
    safe = eligible.copy()
    for i in np.flatnonzero(eligible):
        clip, t = rows[i]
        for step in (-1, 1):
            j = i + step
            while 0 <= j < len(rows) and rows[j][0] == clip and abs(rows[j][1]-t) <= 2.0:
                if refs & visible[j]:
                    safe[i] = False
                    break
                j += step
    return parts[0], safe if safe.any() else eligible
