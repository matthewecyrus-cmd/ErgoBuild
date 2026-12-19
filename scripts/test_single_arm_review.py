import unittest
import numpy as np
from single_arm_review import predict


class SingleReview(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(91).uniform(-10,100,(101,3,5))
        self.b=np.zeros((101,2,16,7))
        self.b[:,:,6:8,1]=100

    def test_alignment(self):
        with self.assertRaises(ValueError):
            predict(self.x,self.b[:-1])

    def test_ties(self):
        self.x[:]=35
        self.assertTrue(all('rightUpper' in row for row in predict(self.x,self.b)))

    def test_limits_and_elbows(self):
        before=predict(self.x,self.b,'baseline')
        after=predict(self.x,self.b)
        self.assertEqual(sum('rightUpper' in row for row in after),96)
        for k in ('leftElbow','rightElbow'):
            self.assertEqual([r[k] for r in before],[r[k] for r in after])

    def test_descent(self):
        self.x[:]=60
        self.b[50:,:,6:8,1]+=100
        out=predict(self.x,self.b)
        self.assertAlmostEqual(out[0]['rightUpper'],60)
        self.assertAlmostEqual(out[-1]['rightUpper'],51)

    def test_nonfinite(self):
        self.x[0,0,0]=np.nan
        with self.assertRaises(ValueError):
            predict(self.x,self.b)
