import csv,tempfile,unittest
from pathlib import Path
from measurement_outcome_gate import KEYS,digest,full_evaluation,metrics,joined_csv
class OutcomeGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.refs=self.root/'refs.csv';self.preds=self.root/'preds.csv'
        self.rows=[('s1','r','0','0','RULA',2),('s1','r','2','0','RULA',7),('s2','r','0','0','RULA',2),('s2','r','0','1','RULA',7)]
        self.write(self.refs,(*KEYS,'ref_score'),self.rows)
        self.write(self.preds,(*KEYS,'baseline_score','candidate_score'),[(*r,r[-1]) for r in self.rows])
        self.manifest={'reference_sha256':digest(self.refs),'reference_kind':'independent_full_assessment','reference_provenance':'synthetic test only','holdout_subjects':['s1','s2'],'development_subjects':['d1'],'frozen_baseline_id':'b','frozen_candidate_id':'c',
        'schemes':{'RULA':{'elevated_score':5,'min_subjects':2,'min_frames':4,'min_subject_high':1,'min_subject_low':1,'min_coverage_pct':95,'min_exact_pct':80,'min_within_1_pct':80,'min_action_agreement_pct':80,'min_elevated_recall_pct':75,'max_false_elevated_pct':15,'max_recall_regression_pp':0,'max_exact_regression_pp':0,'max_false_elevation_regression_pp':0}}}
    def tearDown(self):self.tmp.cleanup()
    def write(self,p,header,rows):
        with p.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(header);w.writerows(rows)
    def run_gate(self):return full_evaluation(self.refs,self.preds,self.manifest)
    def test_perfect_statistical_only(self):
        r=self.run_gate();self.assertTrue(r['statistical_gate_passed']);self.assertFalse(r['promotion_approved'])
        self.assertEqual(r['schemes']['RULA']['all']['candidate']['n_reference'],4)
    def test_missing_row_penalized(self):
        self.write(self.preds,(*KEYS,'baseline_score','candidate_score'),[(*r,r[-1]) for r in self.rows[:-1]])
        r=self.run_gate();self.assertFalse(r['statistical_gate_passed']);self.assertEqual(r['schemes']['RULA']['all']['candidate']['elevated_recall_pct'],50)
    def test_missing_value_penalized(self):
        self.write(self.preds,(*KEYS,'baseline_score','candidate_score'),[(*r,r[-1] if i!=1 else '') for i,r in enumerate(self.rows)])
        r=self.run_gate();self.assertFalse(r['statistical_gate_passed']);self.assertEqual(r['schemes']['RULA']['all']['candidate']['coverage_pct'],75)
    def test_missing_classes(self):
        self.assertIsNone(metrics([(2,2)],5,(2,4,6,7))['elevated_recall_pct'])
    def test_all_low_cannot_pass(self):
        low=[(*r[:-1],2) for r in self.rows]
        self.write(self.refs,(*KEYS,'ref_score'),low)
        self.write(self.preds,(*KEYS,'baseline_score','candidate_score'),[(*r,2) for r in low])
        self.manifest['reference_sha256']=digest(self.refs)
        self.assertFalse(self.run_gate()['statistical_gate_passed'])
    def test_duplicates(self):
        self.write(self.preds,(*KEYS,'baseline_score','candidate_score'),[(*r,r[-1]) for r in self.rows+[self.rows[0]]])
        with self.assertRaisesRegex(ValueError,'duplicate'):self.run_gate()
    def test_unknown_id(self):
        self.write(self.preds,(*KEYS,'baseline_score','candidate_score'),[(*r,r[-1]) for r in self.rows]+[('sX','r','0','3','RULA',2,2)])
        with self.assertRaisesRegex(ValueError,'unknown'):self.run_gate()
    def test_overlap(self):
        self.manifest['development_subjects']=['s1']
        with self.assertRaisesRegex(ValueError,'overlap'):self.run_gate()
    def test_lock(self):
        self.refs.write_text(self.refs.read_text()+'\n')
        with self.assertRaisesRegex(ValueError,'lock mismatch'):self.run_gate()
    def test_reference_component_rejected(self):
        self.manifest['reference_kind']='retrospective_exposed_not_independent'
        with self.assertRaisesRegex(ValueError,'not declared independent'):self.run_gate()
    def test_out_of_range(self):
        self.write(self.preds,(*KEYS,'baseline_score','candidate_score'),[(*r,8) for r in self.rows])
        with self.assertRaisesRegex(ValueError,'domain'):self.run_gate()
    def test_component_within_one_not_defined(self):
        self.assertIsNone(metrics([(1,2)],2,None)['within_1_pct'])
if __name__=='__main__':unittest.main()
