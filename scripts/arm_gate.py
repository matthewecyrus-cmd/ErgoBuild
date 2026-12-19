"""Fail closed when any pooled arm measurement is missing or fails on either cohort."""
from pathlib import Path
import math,json,sys
def check(data):
    groups={'all':5454,'loo':21042}
    keys=('leftElbow','rightElbow','rightUpper')
    result={}
    assert set(data)==set(groups)
    assert data['all'].keys()==data['loo'].keys()
    for name in data['all']:
        issues=[]
        for cohort,n in groups.items():
            d=data[cohort][name]['overall']
            if set(d)!=set(keys):raise ValueError('Incomplete arm set')
            for k,m in d.items():
                expected=21020 if cohort=='loo' and k=='rightUpper' else n
                if m['reference']!=expected or not 0<=m['available']<=expected:raise ValueError('Mismatched reference count')
                if m['coverage']!=m['available']/expected:raise ValueError('Inconsistent coverage')
                limits={'mae':(0,5),'p90':(0,10),'bandAgreement':(.85,1),'coverage':(.95,1)}
                failed=[field for field,(lo,hi) in limits.items() if m[field] is None or not math.isfinite(m[field]) or not lo<=m[field]<=hi]
                if m['finalPass']!=(not failed):raise ValueError('Inconsistent pass flag')
                if failed:issues.append(dict(cohort=cohort,angle=k,failed=failed))
        result[name]=dict(pooledBothGroupsPass=not issues,failures=issues)
    return result
if __name__=='__main__':
    result=check({g:json.loads(Path('arm-comparison-'+g+'.json').read_text()) for g in ['all','loo']})
    Path('arm-gate.json').write_text(json.dumps(result,indent=2))
    tested=sys.argv[1] if len(sys.argv)>1 else 'frozen'
    print(tested,result[tested])
    sys.exit(0 if result[tested]['pooledBothGroupsPass'] else 1)
