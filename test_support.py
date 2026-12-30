import unittest
import numpy as np
from PIL import Image
from colors import observe
from support import check, handoff, object_mask


class SupportTests(unittest.TestCase):
    def test_vehicle_attribute(self):
        im = Image.new("RGB",(120,60),"blue")
        frame = observe(im,[("truck",.9,.5,.5,.8,.7)])
        meta = {"colors":[frame]}
        self.assertFalse(object_mask("a green truck",meta)[0])
        self.assertTrue(object_mask("a blue truck",meta)[0])

    def test_headwear_ignores_shirt_and_vehicle_modifier(self):
        im = Image.new("RGB",(80,160),"red")
        im.paste("blue",(0,0,80,40))
        meta = {"colors":[observe(im,[("person",1,.5,.5,1,1)])]}
        self.assertFalse(object_mask("someone wearing a red hat",meta)[0])
        self.assertTrue(object_mask("someone wearing a blue motorcycle helmet",meta)[0])

    def test_location_and_object_must_coincide(self):
        meta = {"frames":[["east",0],["west",0]],"detections":[[["car"]],[]]}
        x = np.eye(2)
        def evaluate(text):
            return check(text,np.array([.4,.2]),meta,x,x[:,None,:],[],lambda _:x[1:])
        self.assertFalse(np.isfinite(evaluate("a car in the courtyard")).any())
        self.assertEqual(evaluate("a fountain in the courtyard").argmax(),1)

    def test_handoff_requires_two_inward_reaches(self):
        a,b = np.zeros((2,17,3))
        for person,x in ((a,10),(b,30)):
            person[5] = [x,10,1]
            person[11] = [x,20,1]
            person[9] = [x,15,1]
        a[9,0] = 20
        self.assertEqual(handoff([a,b]),0)
        b[9,0] = 21
        self.assertGreater(handoff([b,a]),.5)
        b[9,2] = 0
        self.assertEqual(handoff([a,b]),0)
