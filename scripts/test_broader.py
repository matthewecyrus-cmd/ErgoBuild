import unittest
import numpy as np
from broader_fit import records
from broader_review import blend,cautious
from frozen_view_predict import SUBJECTS


class BroaderTests(unittest.TestCase):
    def test_split(self):
        ids=[(s,t,c) for _,s,t,c,g in records()]
        self.assertEqual(len(ids),148)
        self.assertEqual(len(set(ids)),148)
        self.assertFalse({s for s,t,c in ids}.intersection(SUBJECTS))

    def test_coverage(self):
        rng=np.random.default_rng(100)
        tracks=np.zeros((200,2,16,7))
        tracks[:,:,6:8,1]=100
        x=rng.uniform(10,100,(200,3,5))
        r=rng.uniform(10,100,(200,3))
        for rows in blend(x,r,tracks):
            self.assertEqual(len(rows),200)
            self.assertGreaterEqual(sum('rightUpper' in row for row in rows),190)
            self.assertTrue(all('leftElbow' in row and 'rightElbow' in row for row in rows))

    def test_abstention(self):
        x=np.random.default_rng(1).uniform(20,90,(99,3,5))
        rows=[dict(leftElbow=55.,rightElbow=60.) for _ in x]
        out=cautious(x,x[:,:,4],rows)
        for k in rows[0]:
            self.assertEqual(sum(k in r for r in out),95)
            self.assertEqual(sum(k in r for r in rows),99)
        x.fill(55.)
        self.assertEqual(cautious(x,x[:,:,4],rows),rows)

    def test_equal_values(self):
        tracks=np.zeros((20,2,16,7))
        tracks[:,:,6:8,1]=100
        a,b=blend(np.full((20,3,5),55.),np.full((20,3),55.),tracks)
        self.assertEqual(a,b)
