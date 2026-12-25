import unittest
import numpy as np
from measurement_hybrid import personalized,hybrid
class HybridTests(unittest.TestCase):
    def test_exact_right_angle(self):
        p=np.tile([[0.,0,0],[1,0,0],[1,1,0]],(30,1,1));c=np.ones((30,3))
        r,e,v,w,n=personalized(p,c,(0,1,2))
        np.testing.assert_allclose(e,90);np.testing.assert_allclose(v,90)
        self.assertEqual(n,30);np.testing.assert_allclose(w,.5)
    def test_insufficient_anchors(self):
        p=np.tile([[0.,0,0],[1,0,0],[1,1,0]],(19,1,1));c=np.ones((19,3))
        r,e,v,w,n=personalized(p,c,(0,1,2))
        self.assertTrue(np.isnan(e).all());self.assertTrue((w==0).all())
    def test_low_confidence_falls_back(self):
        p=np.tile([[0.,0,0],[1,0,0],[1,1,0]],(30,1,1));c=np.ones((30,3));c[0,1]=.2
        r,e,v,w,n=personalized(p,c,(0,1,2))
        self.assertEqual(w[0],0);self.assertTrue(np.isnan(e[0]))
    def test_fallback_and_missing(self):
        x,used=hybrid([40,60,np.nan],[20]*3,[60]*3,[60]*3,[0,.5,.5],'blend')
        np.testing.assert_allclose(x,[40,60,np.nan]);self.assertEqual(used.tolist(),[False,True,False])
    def test_residual_bounded(self):
        x,_=hybrid([75],[10],[100],[100],[.5],'residual')
        np.testing.assert_allclose(x,[85])
    def test_bad_geometry(self):
        p=np.tile([[0.,0,0],[1,0,0],[1,1,0]],(30,1,1));p[0,2]=[12,1,0];c=np.ones((30,3))
        r,e,v,w,n=personalized(p,c,(0,1,2));self.assertEqual(w[0],0)
if __name__=='__main__':unittest.main()
