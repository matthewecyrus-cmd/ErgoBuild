from limb import *
def predict(x,nets):
    preds=[]
    for p in nets:
        z=np.clip(np.nan_to_num((x-p['mu'])/p['sd']),-4,4)
        preds.append(api['original']['forward'](z,[p[f'w{i}'] for i in range(6)])*p['scale']+p['center'])
    y=gaussian_filter1d(np.mean(preds,0),.55,axis=0,mode='nearest')
    u,f=y[:,2:5],y[:,5:8]
    return np.column_stack([y[:,:2],angles(u,f),np.degrees(np.arctan2(u[:,2],u[:,1]))])
def replay(root='.',mode='fold'):
    result={}
    for tag,held in ([('forward',api['second']),('reverse',api['test'])] if mode=='fold' else [('all',{'4801','4827'})] if mode=='all' else [(s,{s}) for s in sorted(api['test']|api['second'])]):
        nets=[dict(np.load(f'limb-{tag}-{s}.npz')) for s in [70,71,72,73]]
        for path in sorted((Path(root)/'arms').glob('*.npz')):
            if path.stem.split('-')[0] not in held:continue
            data=np.load(path)
            for side in (0,1):
                x=features(data["tracks"],np.load(Path(root)/'tracks'/path.name)["tracks"],side)
                for frame,v in zip(data['frames'],predict(x,nets)):
                    row=result.setdefault(path.stem+'-'+str(frame),{})
                    row[keys[side]]=v[::2].tolist()
                    if side:row[keys[5]]=v[1::2].tolist()
    if mode!='all':assert len(result)==21042
    Path('limb-'+mode+'.json').write_text(json.dumps(result,allow_nan=False))
if __name__=='__main__':
    import sys
    replay(*sys.argv[1:])
