import unittest
from unittest.mock import patch
import numpy as np
from arm_consensus import consensus, consensus_screen, reach_limit, projection
from selector_diagnostic import lower_bound


class ConsensusTests(unittest.TestCase):
    def test_circular_reach(self):
        self.assertEqual(reach_limit(179,-174,10),-176)
        self.assertEqual(reach_limit(-179,174,10),176)
        self.assertEqual(reach_limit(90,80,30),80)

    def test_projection_scale(self):
        pts=np.zeros((20,3,8,2))
        pts[:,:,3,1]=1
        pts[:,:,5]=[1,1]
        np.testing.assert_allclose(projection(pts),90)
        np.testing.assert_allclose(projection(pts*20),90)

    def test_missing_and_left(self):
        a=np.ones((20,50,3))
        b=np.ones((20,2,16,7))
        prior=np.full((20,3),np.nan)
        prior[:,0]=np.arange(20)
        for z in (-.3,.3):
            b[:,:,0,5]=1+z
            np.testing.assert_array_equal(consensus(a,b,prior),prior)

    def test_no_automatic_change(self):
        base=dict(automatic=[{'rightElbow':45}],review=False)
        with patch('arm_consensus.occlusion_screen',return_value=base):
            self.assertIs(consensus_screen(None,None,None,None),base)

    def test_lower_bound(self):
        r=lower_bound(range(20),20)
        self.assertEqual(r['fewestAllowed'],19)
        self.assertEqual(r['idealP90'],17)
        self.assertEqual(r['idealMAE'],9)
        self.assertFalse(lower_bound(range(18),20)['feasibleCoverage'])
