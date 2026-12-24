import unittest
import numpy as np
import motionbert_comfi as m

class TestMotionBertComfi(unittest.TestCase):
    def test_mapping(self):
        raw=np.zeros((3,133,3),np.float32)
        raw[...,0]=np.arange(133)
        raw[...,1]=2*np.arange(133)
        raw[...,2]=.8
        raw[:,8,2]=.19
        raw[1,6]=np.nan
        out=m.coco_to_h36m(raw)
        np.testing.assert_allclose(out[0,:,0],[11.5,12,14,16,11,13,15,8.5,5.5,0,1.5,5,7,9,6,8,10])
        self.assertAlmostEqual(float(out[0,15,2]),.19)
        np.testing.assert_array_equal(out[1,14],0)
        np.testing.assert_array_equal(out[1,7],0)
        x=m.normalize_clip(out)
        self.assertEqual(x.shape,(3,17,3))
        self.assertTrue(np.isfinite(x).all())
        self.assertAlmostEqual(float(x[0,15,2]),.19)
        np.testing.assert_array_equal(x[1,14],0)
        np.testing.assert_allclose(m.flip(m.flip(x)),x)
    def test_windows(self):
        for n in [1,13,243,244,661]:
            covered=np.zeros(n,int)
            for a,b in m.windows(n):
                covered[a:b]+=1
                self.assertLessEqual(b-a,243)
            self.assertTrue((covered>0).all())
    def test_overlap_preserves_order(self):
        x=np.zeros((661,17,3),np.float32)
        # Artificial equivariant predictor: 3D output equals input for this test.
        x[:,1,0]=np.arange(661)
        x[:,13,1]=10
        out=m.temporal_inference(x,lambda a:a)
        np.testing.assert_allclose(out,x,atol=1e-5)
    def test_flexion(self):
        s=np.array([[0,0],[0,0],[0,0]],float)
        e=np.array([[1,0],[1,0],[1,0]],float)
        w=np.array([[2,0],[1,1],[0,0]],float)
        np.testing.assert_allclose(m.flexion(s,e,w),[0,90,180])
    def test_result_schema(self):
        reference={"angles":[dict(leftElbow=80,rightElbow=100)]}
        pred={"leftElbow":np.array([75.]),"rightElbow":np.array([90.])}
        raw=np.zeros((1,133,3))
        raw[:,8,2]=.4
        rows=m.rows_for(0,np.array([0]),reference,pred,raw,"test")
        self.assertEqual(rows[0]["id"],"4827-SideOverhead-0-0")
        self.assertEqual(rows[0]["actual"]["rightElbow"],90)
        self.assertIn("rightElbow",rows[0]["review"])
        self.assertEqual(rows[0]["fit"],{})
        self.assertTrue(rows[0]["accepted"])

if __name__=="__main__":
    unittest.main()
