import unittest
import numpy as np
from occlusion_review import refine, bridge, overhead


class OcclusionTests(unittest.TestCase):
    def test_one_second(self):
        v = np.full(11,100.)
        v[[0,-1]] = [0,10]
        np.testing.assert_allclose(bridge(v,v==100),np.arange(11))

    def test_no_extrapolation(self):
        v = np.r_[100.,0.,np.full(10,100.),11.,100.]
        np.testing.assert_array_equal(bridge(v,v==100),v)

    def test_missing(self):
        v = np.array([0,100,np.nan,100,20])
        np.testing.assert_array_equal(bridge(v,v==100),v)

    def test_grid(self):
        with self.assertRaises(ValueError):
            overhead(np.zeros((10,50,3)),np.zeros((9,90,160),np.uint8))

    def test_motion_gate(self):
        a = np.zeros((12,50,3))
        a[:,:2,:2] = [640,360]
        a[:,6:8,:2] = [640,520]
        a[:,3,:2] = [560,280]
        a[:,5,:2] = [520,220]
        b = np.zeros((12,2,16,7))
        b[:,:,0,5] = -.3
        v = np.zeros((12,3))
        g = np.zeros((12,90,160),np.uint8)
        np.testing.assert_array_equal(refine(a,b,v,g),v)
        np.testing.assert_allclose(refine(a,b,v)[:,2],135)
        g[:,30:40,70:80] = 240
        np.testing.assert_allclose(refine(a,b,v,g)[:,2],135)
        b[:,:,3,6] = 1
        np.testing.assert_array_equal(refine(a,b,v,g),v)
        b[:,:,3,6] = 0
        b[:,:,0,5] = 0
        np.testing.assert_array_equal(refine(a,b,v,g),v)
