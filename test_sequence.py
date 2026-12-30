import unittest
import numpy as np
from sequence import recovery, appearance, ordered
from evidence import pose_scores, refine


def pose(bent=False, offset=0):
    p=np.zeros((17,3))
    for j,y in [(0,15 if bent else 8),(5,14 if bent else 10),(11,18),(15,28)]:
        p[j]=[10+offset,y,1]
    return p


class SequenceTests(unittest.TestCase):
    def test_bend_then_recover(self):
        rows=[('sample',t) for t in (5,6,7)]
        people=[[pose()],[pose(True)],[pose()]]
        self.assertEqual(list(recovery(rows,people)>0),[False,False,True])

    def test_no_cross_clip_or_person(self):
        people=[[pose(True)],[pose()]]
        self.assertFalse(recovery([('a',0),('b',1)],people).any())
        people[1]=[pose(offset=40)]
        self.assertFalse(recovery([('a',0),('a',1)],people).any())

    def test_before_first_detection(self):
        rows=[('a',0),('a',1),('a',2),('b',0)]
        boxes=[[['truck']],[['truck'],['person']],[['truck']],[['truck']]]
        self.assertEqual(list(appearance(rows,boxes,'truck','person')),[True,False,False,False])

    def test_direction_after_reference(self):
        meta=dict(frames=[('x',t) for t in range(4)],
                  detections=[[['person',.9,x,.4,.1,.2]] for x in (.6,.55,.50,.45)])
        scores=np.array([-np.inf,-np.inf,.4,.6])
        def run(direction):
            return ordered('a person walking '+direction+' after a visitor arrives',scores,meta)
        self.assertEqual(list(np.isfinite(run('left'))),[False,False,True,False])
        self.assertFalse(np.isfinite(run('right')).any())

    def test_cached_reach(self):
        people=[[pose()],[pose()]]
        people[1][0][7]=[15,10,1]
        people[1][0][9]=[20,10,1]
        meta=dict(frames=[('clip',0),('clip',1)],fps=1)
        data=pose_scores('reach',meta['frames'],people,1)
        args=('a person reaching',np.array([.3,.2]),meta,None,people,None)
        np.testing.assert_array_equal(refine(*args),refine(*args,actions={'reach':data}))
