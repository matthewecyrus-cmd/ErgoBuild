import unittest
import numpy as np
from expanded_train import recordings,BASE
from frozen_view_predict import SUBJECTS
from sequence_arm import context


class SplitTests(unittest.TestCase):
    def test_disjoint(self):
        original=list(recordings(False))
        extra=list(recordings(True))
        self.assertEqual(len(original),96)
        self.assertEqual(len(extra),24)
        self.assertEqual(len({(s,t,c) for _,s,t,c in original+extra}),120)
        self.assertEqual({s for _,s,t,c in original+extra},set(BASE))
        self.assertFalse(set(BASE).intersection(SUBJECTS))

    def test_views(self):
        extra=list(recordings(True))
        for task in {r[2] for r in extra}:
            rows=[r for r in extra if r[2]==task]
            self.assertEqual(len(rows),4)
            self.assertEqual(len({r[1] for r in rows}),2)
            self.assertEqual(len({r[3] for r in rows}),2)

    def test_recording_boundaries(self):
        for length in (1,7,100):
            i=context(length)
            self.assertTrue(np.all((i>=0)&(i<length)))
            np.testing.assert_array_equal(i[:,2],np.arange(length))
