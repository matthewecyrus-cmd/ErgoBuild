"""Data-free screening tests. Run with python scripts/test_arm_support.py."""
import unittest
from unittest.mock import patch
import numpy as np
import arm_support as arm

class TestSupport(unittest.TestCase):
    def setUp(self):
        self.a=np.ones((25,50,3))
        self.b=np.ones((25,2,16,7))
        self.src=[dict(leftElbow=10.,rightUpper=90.) for _ in self.a]
        self.model=(np.array([[0.,0.]]),np.ones(2),1.)
    def test_aligned_only(self):
        with self.assertRaises(ValueError):arm.screen(self.a[1:],self.b,self.src,self.model)
    def test_boundary(self):
        with patch.object(arm,'signature',return_value=np.array([0.,1.])):
            r=arm.screen(self.a,self.b,self.src,self.model)
            self.assertFalse(r['review'])
            self.assertIs(r['automatic'],self.src)
    def test_invalid_and_unfamiliar(self):
        for sig in (np.array([0.,1.1]),np.array([np.nan,0.])):
            with patch.object(arm,'signature',return_value=sig),patch.object(arm,'review_estimates',return_value=np.tile([2.,3.,np.nan],(25,1))):
                r=arm.screen(self.a,self.b,self.src,self.model)
                self.assertTrue(r['review'])
                self.assertEqual(r['automatic'],[{}]*25)
                self.assertEqual(r['angles'],[dict(leftElbow=2.)]*25)
if __name__=='__main__':unittest.main()
