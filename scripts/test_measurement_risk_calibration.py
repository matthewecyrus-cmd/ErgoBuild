import unittest
import numpy as np
from pathlib import Path
from importlib.machinery import SourceFileLoader
cal=SourceFileLoader('risk_calibration',str(Path(__file__).with_name('measurement-risk-calibration.py'))).load_module()
class CalibrationTest(unittest.TestCase):
    def test_training_improvement(self):
        x=np.array([65.,80.,65.,80.]);ref=np.array([50.,80.,50.,80.]);s=np.array(['a','a','b','b'])
        lo,hi=cal.choose(x,ref,x,s)
        self.assertEqual(cal.predict(x,lo,hi).tolist(),[True,False,True,False])
    def test_no_gain_defaults(self):
        x=np.array([50.,80.,50.,80.]);s=np.array(['a','a','b','b'])
        self.assertIsNone(cal.choose(x,x,x,s))
    def test_disallows_tradeoff_on_training_subject(self):
        x=np.array([65.,80.,65.,80.]);r=np.array([50.,80.,80.,80.]);s=np.array(['a','a','b','b'])
        self.assertIsNone(cal.choose(x,r,x,s))
if __name__=='__main__':unittest.main()
