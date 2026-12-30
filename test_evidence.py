import unittest
import numpy as np
from evidence import extension, pose_scores, refine
from details import tiles
from PIL import Image


def skeleton(y, wrist=10):
    p = np.zeros((17,3))
    p[5] = [10,y,1]
    p[7] = [(10+wrist)/2,y+3,1]
    p[9] = [wrist,y+6,1]
    p[11] = [10,y+10,1]
    return p


class EvidenceTests(unittest.TestCase):
    def test_rising_beats_standing(self):
        people = [[skeleton(y)] for y in (30,30,25,20,20,20)]
        score = pose_scores("rise",[("hall",i/2) for i in range(6)],people,2)
        self.assertEqual(score.argmax(),2)
        self.assertEqual(score[-2],0)

    def test_rise_stops_at_clip_boundary(self):
        people = [[skeleton(y)] for y in (30,25,20)]
        self.assertFalse(pose_scores("rise",[("a",0),("a",.5),("b",0)],people,2).any())

    def test_reach_needs_wrist(self):
        extended = skeleton(10,20)
        self.assertGreater(extension(extended),extension(skeleton(10)))
        extended[9,2] = 0
        self.assertEqual(extension(extended),0)

    def test_peripheral_views(self):
        img = Image.new('RGB',(160,90))
        img.paste('white',(0,45,8,60))
        self.assertIsNone(img.crop((35,0,125,90)).getbbox())
        self.assertTrue(any(tile.getbbox() for tile in tiles(img)))

    def test_local_evidence_can_recover_other_clip(self):
        scores = np.array([.25,.2])
        meta = dict(frames=[('a',0),('b',0)])
        regions = np.array([[[0.,1.]],[[1.,0.]]])
        result = refine('Locate cups on a counter', scores, meta,regions,[],lambda t:np.eye(2)[[0,0]])
        self.assertEqual(result.argmax(),1)
