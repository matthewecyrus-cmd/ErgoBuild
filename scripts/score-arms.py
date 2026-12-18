"""Read references only after predictions have been frozen."""
import json,sys,runpy,numpy as np
from pathlib import Path
api=runpy.run_path(str(Path(__file__).with_name('bilateral.py')))
targets=('leftElbow','rightElbow','rightUpper')
def read(p):return json.loads(Path(p).read_text())
def score(rows,pred,tag):
    assert len(rows)==len(pred) and set(pred)=={r['id'] for r in rows}
    groups={}
    for row in rows:
        sub,t,cam,_=row['id'].split('-')
        for name in ['overall',sub,t,t+'-'+cam,'-'.join((sub,t,cam))]:
            groups.setdefault(name,[]).append(row)
    out={g:{k:api['score'](subset,pred,k) for k in targets} for g,subset in groups.items()}
    print(tag,len(rows),len(groups),out['overall'])
    Path(tag+'-scores.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':
    if sys.argv[1]=='independent':
        pred=read('independent-arms.json')
        rows=[]
        for s in ['4801','4827']:
            for t in ['Lifting','Crouching','SideOverhead']:
                ref=read(f'blindref/{s}-{t}.json')
                for c in (0,2):
                    name=f'{s}-{t}-{c}'
                    track=np.load('independent/tracks/'+name+'.npz')
                    assert int(track['count'])==ref['count']
                    assert np.array_equal(track['frames'],np.arange(0,ref['count'],4))
                    for j,a in enumerate(ref['angles']):
                        rows.append(dict(id=name+'-'+str(j*4),expected=a))
        score(rows,pred,'independent')
    else:
        rows=[dict(id=r['id'],expected={k:float(q) for k,q in zip(api['keys'],v) if np.isfinite(q)}) for g,rr,y in api['load_trials']() if g[0] not in api['train'] for r,v in zip(rr,y)]
        score(rows,read('development-arms.json'),'development')
        score(rows,read('standalone-arms.json'),'standalone')
