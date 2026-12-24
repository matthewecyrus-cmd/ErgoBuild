import unittest
import numpy as np
from temporal_arm_solver import solve, angle, ARM

class TestTemporalArm(unittest.TestCase):
    def test_exact_projection_and_length(self):
        # An ideal, fixed-scale arm with known depth that is represented in
        # its world estimate. No data from the COMFI benchmark.
        n=120
        w=np.zeros((n,33,3))
        for idx,xyz in {11:[-.2,0,0],12:[.2,0,0],23:[-.15,.5,0],24:[.15,.5,0],14:[.2,.24,.18],16:[.2,.48,0]}.items():
            w[:,idx]=xyz
        width,height=1280,720
        p=w.copy()
        p[...,0]=(640+w[...,0]*250)/width
        p[...,1]=(360+w[...,1]*250)/height
        c=np.ones((n,33,2))
        pred,joints,_,diag=solve(p,w,c,40,width,height)
        expected=angle(w[:,14]-w[:,12],w[:,16]-w[:,14])
        np.testing.assert_allclose(pred,expected,atol=1e-5)
        self.assertLess(diag["maxBoneLengthErrorM"],1e-8)
        self.assertLess(diag["meanReprojectionErrorPixels"],1e-7)
        self.assertEqual(diag["validFrames"],n)
        self.assertEqual(diag["ambiguousFramesWithMultipleFeasibleSigns"],n)

if __name__=="__main__":
    unittest.main()
