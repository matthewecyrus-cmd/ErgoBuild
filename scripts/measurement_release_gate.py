"""Fail-closed retrospective COMFI component regression gate.
No model inference, no production promotion. Comparison requires an externally
specified complete native-frame ID set and explicit matched reference stream.
Categories are base posture components, NOT full ergonomic risk scores.
"""
import math

JOINTS=('leftElbow','rightElbow','leftKnee','rightKnee')
STREAM='anatomical_biomechanical_model'
def number(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)
def angle(x):
    return float(x) if number(x) and 0<=x<=180 else None
def category(j,x):
    if j not in JOINTS: raise ValueError('unsupported joint')
    x=angle(x)
    if x is None:return None
    if 'Elbow' in j:return 1 if 60<=x<=100 else 2
    return 1 if x<=30 else 2 if x<=60 else 3
def conservative_category(j,backbone,alternate):
    """No fallback if backbone missing; no change to reported degrees.
    Elevated is a category, never max degrees (elbow can be elevated at 50)."""
    b,c=category(j,backbone),category(j,alternate)
    return b if c is None or b is None else max(b,c)
def evaluate(j,rows):
    n=len(rows)
    if not n:raise ValueError('empty reference')
    def pct(a,b):return 100*a/b if b else None
    def side(which):
        e=[];scored=0;exact=0;under=0;false=0;hit=0;severe_hit=0;high=0;low=0;severe=0;cats=0
        for row in rows:
            r=angle(row['reference_deg'])
            if r is None:raise ValueError('missing or impossible reference')
            rb=category(j,r);p=angle(row[which+'_deg']);pc=row[which+'_category']
            if pc is not None and (type(pc)!=int or pc not in ((1,2) if 'Elbow' in j else (1,2,3))):raise ValueError('invalid category')
            if p is None and pc is not None:raise ValueError('category without angle / corroboration')
            if p is not None:e.append(abs(p-r));scored+=1
            if pc is not None:cats+=1
            high+=rb>1;low+=rb==1;severe+=rb==3
            exact+=pc==rb;under+=pc is None or pc<rb
            false+=rb==1 and pc is not None and pc>1
            hit+=rb>1 and pc is not None and pc>1
            severe_hit+=rb==3 and pc==3
        e.sort()
        return {'reference_count':n,'angle_count':scored,'category_count':cats,
          'coverage_pct':pct(scored,n),'category_coverage_pct':pct(cats,n),
          'mae_deg':sum(e)/len(e) if e else None,'p90_deg':e[math.ceil(.9*len(e))-1] if e else None,
          'exact_pct_all':pct(exact,n),'elevated_recall_pct_all':pct(hit,high),'severe_recall_pct_all':pct(severe_hit,severe),
          'false_elevated_pct_all_low':pct(false,low),'under_or_missing':under,
          'reference_elevated_count':high,'reference_neutral_count':low,'reference_severe_count':severe}
    b,c=side('baseline'),side('candidate'); failures=[]
    if not b['angle_count'] or not b['category_count']:failures.append('baseline_missing')
    if not c['angle_count'] or not c['category_count']:failures.append('candidate_missing')
    # Missing reference classes are not silently declared 100% recall. Report undefined.
    for k in ('coverage_pct','category_coverage_pct','exact_pct_all','elevated_recall_pct_all','severe_recall_pct_all'):
        if b[k] is not None and (c[k] is None or c[k]+1e-9<b[k]):failures.append(k+'_regressed')
    for k in ('mae_deg','p90_deg','false_elevated_pct_all_low','under_or_missing'):
        if b[k] is not None and (c[k] is None or c[k]>b[k]+1e-9):failures.append(k+'_regressed')
    if not b['reference_elevated_count'] or not b['reference_neutral_count']:failures.append('insufficient_class_support')
    return {'baseline':b,'candidate':c,'regression_pass':not failures,'failures':failures}
def audit(rows,expected_ids):
    expected=set(expected_ids)
    if not expected:raise ValueError('empty required ID manifest')
    groups={j:{} for j in JOINTS}
    for r in rows:
        j=r['joint'];fid=r['id']
        if j not in groups or fid not in expected or r['reference_stream']!=STREAM:raise ValueError('unknown joint/frame or wrong reference stream')
        if fid in groups[j]:raise ValueError('duplicate joint/frame')
        groups[j][fid]=r
    result={}
    for j,m in groups.items():
        if set(m)!=expected:raise ValueError('incomplete frame coverage in input for '+j)
        rr=list(m.values())
        by_task={t:evaluate(j,[r for r in rr if r['id'].split('-')[1]==t]) for t in sorted({r['id'].split('-')[1] for r in rr})}
        by_camera={v:evaluate(j,[r for r in rr if r['id'].split('-')[2]==v]) for v in sorted({r['id'].split('-')[2] for r in rr})}
        result[j]={'all':evaluate(j,rr),'by_task':by_task,'by_camera':by_camera}
    # Sparse subgroup class support is an explicit hold rather than a pass.
    pass_all=all(x['regression_pass'] for j in result.values() for x in [j['all'],*j['by_task'].values(),*j['by_camera'].values()])
    return {'scope':'retrospective component regression, not release certification','frame_view_count':len(expected),'joints':result,
       'all_regression_gates_passed':pass_all,'production_approved':False,
       'production_blockers':['not an independent validation cohort','unvalidated neck/wrist/twist/modifiers and full action levels','checkpoint commercial-use provenance unresolved','no target Windows latency validation']}
