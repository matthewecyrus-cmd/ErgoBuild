from pathlib import Path
import json,unittest
import numpy as np
from arm_motion_review import motion_screen,visibility_warnings,estimate
from arm_support import fit
class MotionTests(unittest.TestCase):
    def setUp(self):
        self.a=np.zeros((40,50,3))
        self.b=np.zeros((40,2,16,7))
        self.b[:,:,:,6]=1
        for s in (0,1):
            for j,k in enumerate([s,s+2,s+4,s+6]):
                y=[0,1,2,2][j]
                self.a[:,k,:2]=[1-2*s,y]
                self.b[:,:,k,3:6]=[1-2*s,y,0]
    def test_straight(self):
        np.testing.assert_allclose(estimate(self.a,self.b),0,atol=1e-5)
    def test_right_angle(self):
        self.a[:,5,:2]=[0,1]
        self.b[:,:,5,3:6]=[0,1,0]
        np.testing.assert_allclose(estimate(self.a,self.b)[:,1],90,atol=1e-5)
    def test_low_visibility(self):
        self.b[:,0,3,6]=0
        self.b[:,1,5,6]=0
        flags=visibility_warnings(self.b)
        self.assertTrue(flags['rightElbow'].all())
        self.assertFalse(flags['rightUpper'].any())
        self.assertFalse(flags['leftElbow'].any())
    def test_gap(self):
        self.a[10,3]=np.nan
        self.assertTrue(np.isnan(estimate(self.a,self.b)[10,1]))
    def test_shape(self):
        with self.assertRaises(ValueError):estimate(self.a,self.b[:-1])
if __name__=='__main__':unittest.main()
