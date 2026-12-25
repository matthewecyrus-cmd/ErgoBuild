import unittest
from measurement_release_gate import JOINTS,STREAM,category,conservative_category,evaluate,audit

def rows():
    result=[]
    for j in JOINTS:
        values=[80,50,120] if 'Elbow' in j else [15,45,75]
        for i,x in enumerate(values):
            c=category(j,x)
            result.append(dict(id=f'1-Crouching-0-{i*4}',joint=j,reference_stream=STREAM,reference_deg=x,baseline_deg=x,candidate_deg=x,baseline_category=c,candidate_category=c))
    return result
IDS={'1-Crouching-0-0','1-Crouching-0-4','1-Crouching-0-8'}
class TestGate(unittest.TestCase):
    def test_elbow_lower_and_upper_boundaries(self):
        self.assertEqual([category('leftElbow',v) for v in [50,60,100,101]],[2,1,1,2])
        self.assertEqual(conservative_category('leftElbow',75,50),2)
        self.assertEqual(conservative_category('leftElbow',50,75),2)
    def test_knee_severity(self):
        self.assertEqual([category('leftKnee',x) for x in [30,30.01,60,60.01]],[1,2,2,3])
    def test_missing_and_outside_domain(self):
        for v in [None,float('nan'),-1,181,True]:
            self.assertIsNone(category('leftElbow',v))
            self.assertIsNone(conservative_category('leftElbow',v,90))
    def test_self_control_never_production(self):
        result=audit(rows(),IDS)
        self.assertTrue(result['all_regression_gates_passed'])
        self.assertFalse(result['production_approved'])
    def test_all_missing_fails(self):
        r=rows()
        for x in r:x.update(candidate_deg=None,candidate_category=None)
        result=audit(r,IDS)
        self.assertFalse(result['all_regression_gates_passed'])
        self.assertIn('candidate_missing',result['joints']['leftElbow']['all']['failures'])
    def test_missing_hard_frame_recall_penalized(self):
        r=rows()[:3];r[1].update(candidate_deg=None,candidate_category=None)
        result=evaluate('leftElbow',r)
        self.assertEqual(result['candidate']['elevated_recall_pct_all'],50)
        self.assertAlmostEqual(result['candidate']['exact_pct_all'],200/3)
        self.assertFalse(result['regression_pass'])
    def test_duplicate_and_subset_rejected(self):
        r=rows()
        for rr in [r+r[:1],r[:-1]]:
            with self.assertRaises(ValueError):audit(rr,IDS)
    def test_wrong_reference_rejected(self):
        r=rows();r[0]['reference_stream']='geometric_joint_centers'
        with self.assertRaises(ValueError):audit(r,IDS)
    def test_no_reference_high_is_not_pass(self):
        r=rows()[:3]
        for x in r:x.update(reference_deg=80)
        self.assertIn('insufficient_class_support',evaluate('leftElbow',r)['failures'])
    def test_category_without_angle_rejected(self):
        r=rows();r[0]['candidate_deg']=None
        with self.assertRaises(ValueError):audit(r,IDS)
    def test_false_elevations_guard(self):
        r=rows()[:3];r[0]['candidate_category']=2
        self.assertIn('false_elevated_pct_all_low_regressed',evaluate('leftElbow',r)['failures'])
    def test_severe_knee_recall_regression(self):
        r=rows()[6:9];r[2]['candidate_category']=2
        x=evaluate('leftKnee',r)
        self.assertIn('severe_recall_pct_all_regressed',x['failures'])
    def test_missing_reference_rejected(self):
        r=rows();r[0]['reference_deg']=float('nan')
        with self.assertRaises(ValueError):audit(r,IDS)
if __name__=='__main__':unittest.main()
