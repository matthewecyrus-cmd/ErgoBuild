import unittest
import numpy as np
from measurement_head_hand import measure,visible_mask
def setup():
    a=np.full((1,33,3),np.nan)
    pts={11:[-1,2,0],12:[1,2,0],23:[-1,0,0],24:[1,0,0],7:[-.3,3,0],8:[.3,3,0],0:[0,3,-.4],
    13:[-1,1,0],15:[-1,0,0],17:[-1.2,-1,0],19:[-.8,-1,0]}
    for i,v in pts.items():a[0,i]=v
    return a
class TestGeometry(unittest.TestCase):
    def test_neutral(self):
        a=measure(setup())
        for k in ('neckPitch','neckYaw','neckRoll','leftWristFlexion','leftWristDeviation'):self.assertAlmostEqual(a[k][0],0)
        self.assertTrue(np.isnan(a['rightWristFlexion'][0]))
    def test_pitch(self):
        p=setup();p[0,0]=[0,3+.4*.5,-.4*np.sqrt(.75)]
        self.assertAlmostEqual(measure(p)['neckPitch'][0],30)
    def test_degenerate_hand(self):
        p=setup();p[0,17]=p[0,19]
        self.assertTrue(np.isnan(measure(p)['leftWristFlexion'][0]))
    def test_threshold_required_points(self):
        conf=np.ones((1,33,2));conf[0,0,0]=.64
        self.assertFalse(visible_mask(conf,'neckPitch',.65)[0])
        self.assertTrue(visible_mask(conf,'neckRoll',.65)[0])
if __name__=='__main__':unittest.main()
