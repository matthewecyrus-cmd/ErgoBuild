import unittest
import numpy as np
from measurement_temporal_refiner import refine,flexion,parent_first_projection,endpoint_flexion
class TestRefiner(unittest.TestCase):
    def test_missing_preserved(self):
        a=np.array([1.,1,1,50,1,np.nan,100,100,100,100,100])
        b=refine(a,np.arange(len(a)))
        self.assertTrue(np.isnan(b[5]));np.testing.assert_allclose(b[:5],1,atol=1e-8);np.testing.assert_allclose(b[6:],100,atol=1e-8)
    def test_gap_not_crossed(self):
        a=[1.]*6+[100.]*6;f=np.r_[np.arange(6),np.arange(20,26)]
        b=refine(a,f);np.testing.assert_allclose(b,a,atol=1e-8)
    def test_stride_explicit(self):
        a=[1.,1,50,1,1,1,1];f=np.arange(7)*4
        np.testing.assert_allclose(refine(a,f,step=4),1,atol=1e-8)
        np.testing.assert_allclose(refine(a,f,step=1),a)
    def test_duplicate_and_unsorted_rejected(self):
        for f in [[0,0],[1,0]]:
            with self.assertRaises(ValueError):refine([1,2],np.array(f))
    def test_circular_wrap(self):
        a=np.array([177.,178,179,-180,-179,-178,-177])
        b=refine(a,np.arange(7),circular=True)
        self.assertTrue(np.all(abs(b)>175))
    def test_endpoint_geometry_true_right_angle(self):
        p=np.zeros((21,3,3));p[:,1]=[1,0,0];p[:,2]=[1,1,0];p[-1,1]=[.2,.9,0]
        conf=np.ones((21,3,1));conf[-1,1]=.2
        q,used,n=endpoint_flexion(p,conf,(0,1,2))
        self.assertEqual(n,20);self.assertTrue(used[-1]);self.assertAlmostEqual(q[-1],90)
        self.assertNotAlmostEqual(flexion(p,(0,1,2))[-1],90)
    def test_endpoint_missing_and_impossible_preserve_raw(self):
        p=np.zeros((22,3,3));p[:,1]=[1,0,0];p[:,2]=[1,1,0];p[-2,2]=[5,0,0];p[-1,1]=np.nan
        conf=np.ones((22,3,1));conf[-2:,1]=.2
        q,used,n=endpoint_flexion(p,conf,(0,1,2));self.assertFalse(used.any());self.assertTrue(np.isnan(q[-1]));self.assertAlmostEqual(q[-2],flexion(p,(0,1,2))[-2])
    def test_no_anchors_no_adjustment(self):
        p=np.zeros((2,3,3));p[:,1]=[1,0,0];p[:,2]=[1,1,0]
        q,used,n=endpoint_flexion(p,np.ones((2,3,1)),(0,1,2));self.assertFalse(used.any());self.assertEqual(n,2);np.testing.assert_allclose(q,90)
    def test_project_no_missing_fill(self):
        p=np.zeros((2,3,3));p[:,1]=[1,0,0];p[:,2]=[1,1,0];p[1,2]=np.nan
        q=parent_first_projection(p,np.ones((2,3,1)),[(0,1,2)]);self.assertTrue(np.isnan(q[1,2]).all())
if __name__=='__main__':unittest.main()
