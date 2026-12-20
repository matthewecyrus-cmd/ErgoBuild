import unittest
import numpy as np
from trajectory_arm import context,features
from trajectory_review import combine


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.a=np.random.default_rng(20).normal(100,20,(80,50,3))

    def test_scale_and_translation(self):
        other=self.a.copy()
        other[:,:,:2]=other[:,:,:2]*2+[38,-20]
        for side in (0,1):
            np.testing.assert_allclose(features(self.a,side),features(other,side),atol=1e-5)

    def test_motion_reversal(self):
        x=self.a[:,0,:2]
        blocks=np.split(context(x),7,axis=1)
        reverse=np.split(context(x[::-1])[::-1],7,axis=1)
        for i,(f,b) in enumerate(zip(blocks,reverse)):
            np.testing.assert_allclose(f,-b if i in (4,6) else b,atol=1e-8)

    def test_invalid(self):
        for a in (self.a[:1],self.a[:,:48],self.a*0,self.a*np.nan):
            with self.assertRaises(ValueError):
                features(a,0)

    def test_coverage_and_invariants(self):
        tracks=np.zeros((80,2,16,7))
        tracks[:,:,6:8,1]=100
        reach=np.full((80,3),45.)
        values=np.full((80,3,5),45.)
        rows=combine(values,reach,reach,tracks)
        self.assertEqual(rows,[dict(leftElbow=45,rightElbow=45,rightUpper=45)]*80)
        with self.assertRaises(ValueError):
            combine(values,reach,reach[:-1],tracks)
        with self.assertRaises(ValueError):
            combine(values,reach,reach*np.nan,tracks)

    def test_robust_coverage(self):
        from trajectory_review import robust
        rng=np.random.default_rng(5)
        for ratio in (.5,2):
            values=rng.uniform(20,80,(80,3,5))
            direct=values[:,:,4]
            mixed=np.full((80,2),30.)
            rows=robust(values,direct,direct,ratio,self.a,mixed)
            for key in ('leftElbow','rightElbow','rightUpper'):
                self.assertGreaterEqual(sum(key in row for row in rows),76)
            with self.assertRaises(ValueError):
                robust(values,direct,direct,ratio,self.a[:-1],mixed)
