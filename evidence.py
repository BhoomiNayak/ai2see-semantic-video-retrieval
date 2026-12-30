"""Rank local evidence and estimate actions from COCO keypoints (pixels)."""
import re
import numpy as np


def center(person, joints):
    valid = [person[j][:2] for j in joints if person[j][2] >= .35]
    return np.mean(valid, axis=0) if valid else None


def torso(person):
    shoulder, hip = center(person,(5,6)), center(person,(11,12))
    if shoulder is None or hip is None:
        return None
    scale = np.linalg.norm(shoulder-hip)
    return (shoulder, hip, scale) if scale > 1 else None


def extension(person):
    # Lateral wrist displacement, relative to the torso. Downward resting arms
    # should score poorly even if the person is standing beside the target.
    body = torso(person)
    if not body:
        return 0.
    scores = [0.]
    for arm in (5,6):
        s, e, w = person[[arm, arm+2, arm+4]]
        if min(s[2],e[2],w[2]) < .25:
            continue
        upper, lower = e[:2]-s[:2], w[:2]-e[:2]
        straight = np.linalg.norm(upper+lower)/(np.linalg.norm(upper)+np.linalg.norm(lower)+1e-6)
        scores.append(abs(w[0]-s[0])/body[2] * straight * min(s[2],e[2],w[2]))
    return max(scores)


def rise(body, before, after):
    if not body:
        return 0.
    s, h, size = body
    def nearest(neighbors):
        matches = [b for b in neighbors if b and .5 < b[2]/size < 2
                   and abs(b[1][0]-h[0]) < size]
        return min(matches, key=lambda b: np.linalg.norm(b[1]-h),default=None)
    past, future = nearest(before), nearest(after)
    if not past or not future:
        return 0.
    # Both hips and shoulders must move up. Favor a frame mid-transition.
    scale = max(past[2],size,future[2])
    up = [(past[j][1]-future[j][1])/scale for j in (0,1)]
    mid = min(past[1][1]-h[1],h[1]-future[1][1])/scale
    return max(0., min(up) + min(0.,mid)*2 + mid)


def pose_scores(kind, rows, people, fps):
    if kind == "reach":
        return np.array([max(map(extension,frame),default=0.) for frame in people])
    bodies = [[torso(p) for p in frame] for frame in people]
    scores = np.zeros(len(rows))
    step = max(1,round(.5*fps))
    for i in range(step,len(rows)-step):
        if rows[i-step][0] != rows[i+step][0]:
            continue
        scores[i] = max((rise(b,bodies[i-step],bodies[i+step]) for b in bodies[i]),default=0.)
    return scores


def refine(text, scores, meta, regions, people, encode, actions=None):
    if re.search(r'\b(?:after|once|before)\b',text,re.I):
        return scores
    kind = None
    if re.search(r'\b(?:reach(?:es|ing|ed)?|stretch(?:es|ing)? out)\b',text,re.I):
        kind = 'reach'
    elif re.search(r'\b(?:(?:get(?:s|ting)?|stand(?:s|ing)?|stood|got) up|ris(?:e|es|ing) from)\b',text,re.I):
        kind = 'rise'
    if kind:
        evidence = actions[kind] if actions is not None else pose_scores(kind,meta["frames"],people,meta["fps"])
        if evidence.max() < .2:
            return scores
        # Keep the strongest semantic scene, then choose an action within it.
        winner = meta["frames"][scores.argmax()][0]
        allowed = np.array([clip==winner for clip,t in meta["frames"]])
        if evidence[allowed].max() < .2:
            return scores
        # Keep all times in the best clip. Brief transitions often look
        # less like the text than their much longer end states.
        return np.where(allowed, .25*scores + .75*np.minimum(evidence,1.), -np.inf)

    # For object-on-surface searches, require local support before replacing
    # the global scene. Retain the original timestamp when clips agree.
    parts = re.split(r'\s+(?:on|atop|under|inside|beside)\s+',text,maxsplit=1,flags=re.I)
    if len(parts)!=2 or re.search(r'\b(person|someone|people|man|woman|pedestrian)\b',parts[0],re.I):
        return scores
    subject = re.sub(r'^(?:show|find|locate|identify)\s+(?:me\s+)?','',parts[0],flags=re.I)
    context = re.split(r'\s+(?:near|beside|next to|in front of|at the edge of|by)\s+',
                       parts[1],maxsplit=1,flags=re.I)
    prompts = [text,subject]
    if len(context)==2:
        prompts.append("a photo of "+context[1])
    full, obj, *scene = encode(prompts)
    local = (regions @ ((full+obj)/2)).max(axis=1)
    combined = .35*scores + .65*local
    if scene:
        # A local object match should be consistent with the setting.
        combined = .5 * combined + .5 * (regions.mean(axis=1) @ scene[0])
    rows = meta["frames"]
    return scores if rows[combined.argmax()][0]==rows[scores.argmax()][0] else combined
