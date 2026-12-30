import unittest
from temporal import constraints


class TestTemporal(unittest.TestCase):
    def setUp(self):
        self.rows = [('sample', i/2) for i in range(6)]
        self.car = ['car', .8, .5, .5, .2, .2]
        self.frames = [[self.car], [], *[[['dog', .9, x, .6, .1, .2]] for x in (.3,.4,.5,.6)]]
        self.text = 'A dog moving right once the car has left.'

    def test_window(self):
        _, mask = constraints(self.text, self.rows, self.frames)
        self.assertEqual(mask.tolist(), [False,False,False,True,True,False])

    def test_reentry(self):
        self.frames[4].append(self.car)
        self.assertIsNone(constraints(self.text, self.rows, self.frames))

    def test_reverse(self):
        self.assertIsNone(constraints(self.text.replace("right","left"),self.rows,self.frames))

    def test_no_cross_clip(self):
        self.rows[0] = ("other",0)
        self.assertIsNone(constraints(self.text,self.rows,self.frames))

    def test_missing_reference(self):
        self.assertIsNone(constraints(self.text.replace("car","car and cat"), self.rows,self.frames))

    def test_partial_occlusion(self):
        self.frames[3][0][1] = .25
        self.assertIsNone(constraints(self.text,self.rows,self.frames))
