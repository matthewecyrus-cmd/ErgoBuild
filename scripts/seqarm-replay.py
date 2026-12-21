from sequence_arm import *
def predict(x,nets):
    preds=[]
    for p in nets:
        z=np.clip(np.nan_to_num((x-p['mu'])/p['sd']),-4,4)
        preds.append(forward(z,context(len(z)),[p[f'w{i}'] for i in range(8)])[0]*p['scale']+p['center'])
    y=gaussian_filter1d(np.mean(preds,0),.45,axis=0,mode='nearest')
    u,f=y[:,2:5],y[:,5:8]
    return np.column_stack([y[:,:2],angles(u,f),np.degrees(np.arctan2(u[:,2],u[:,1]))])
def replay(root='.',mode='fold'):
    result={};nets={}
    for sub,x,_,side,ids in dataset(root,False):
        if mode=='all':
            assert sub in ('4801','4827')
            tag=mode
        else:
            if sub not in api['test']|api['second']:continue
            tag=('forward' if sub in api['second'] else 'reverse') if mode=='fold' else sub
        if tag not in nets:nets[tag]=[dict(np.load(f'seqarm-{tag}-{s}.npz')) for s in [78,79,80,81]]
        for i,v in zip(ids,predict(x,nets[tag])):
            row=result.setdefault(i,{})
            row[keys[side]]=v[::2].tolist()
            if side:row[keys[5]]=v[1::2].tolist()
    if mode!='all':assert len(result)==21042
    Path('seqarm-'+mode+'.json').write_text(json.dumps(result,allow_nan=False))
if __name__=='__main__':
    import sys
    replay(*sys.argv[1:])
