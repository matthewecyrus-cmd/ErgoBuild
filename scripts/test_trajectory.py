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

    def test_right_elbow_adjustment_limits(self):
        from trajectory_review import right_elbow_adjustment as adjust
        pitch = np.array([-30., 0., 37.5, 75., 150.])
        np.testing.assert_allclose(adjust(np.zeros(5), pitch), [0, 0, -3, -6, -6])
        np.testing.assert_allclose(adjust(np.ones(5), pitch), [0, 0, 1, 2, 2])
        np.testing.assert_allclose(adjust(np.full(5, .8), pitch), 0, atol=1e-12)

    def test_right_elbow_adjustment_validation(self):
        from trajectory_review import right_elbow_adjustment as adjust
        for confidence, pitch in [([], []), ([0], [1, 2]), ([[1]], [[1]]),
                                  ([np.nan], [90]), ([.7], [np.inf])]:
            with self.assertRaises(ValueError):
                adjust(confidence, pitch)

    def test_adjustment_preserves_other_angles_and_masks(self):
        from unittest.mock import patch
        from trajectory_review import robust
        rng = np.random.default_rng(9)
        values = rng.uniform(30, 110, (80, 3, 5))
        direct = values[:, :, 4]
        arm = self.a.copy()
        arm[:, :, 2] = rng.uniform(.2, .7, (80, 50))
        args = (values, direct, direct, 1.5, arm, direct[:, :2])
        with patch('trajectory_review.right_elbow_adjustment', return_value=0.):
            original = robust(*args)
        revised = robust(*args)
        self.assertNotEqual(original, revised)
        for before, after in zip(original, revised, strict=True):
            self.assertEqual(before.keys(), after.keys())
            for key in ('leftElbow', 'rightUpper'):
                self.assertEqual(before.get(key), after.get(key))
