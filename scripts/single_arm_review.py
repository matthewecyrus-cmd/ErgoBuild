"""Offline COMFI experiment. One 10 Hz recording at a time. No label input."""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth

KEYS=('leftElbow','rightElbow','rightUpper')


def predict(values,tracks,mode='motion'):
    """Model columns are sequence angle/direction, limb angle/direction, compact angle."""
    n=len(values)
    if n<2 or values.shape!=(n,3,5) or tracks.shape!=(n,2,16,7):
        raise ValueError('Require aligned predictions and tracks for a single recording')
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite model prediction')
    elbows=np.sort(values[:,:2,::2],axis=2)[:,:,:2].mean(2)
    q=values[:,2]
    if mode=='baseline':
        upper=np.median(q[:,::2],axis=1)
        risk=q[:,::2].std(1)
        pct=2
    elif mode in ('motion','all','two','uncorrected'):
        # Average the two restored orientations of the SAME camera.
        hips=np.nanmean(tracks[:,:,6:8,:2],axis=1).mean(1)
        shoulders=np.nanmean(tracks[:,:,:2,:2],axis=1).mean(1)
        length=np.nanpercentile(np.linalg.norm(hips-shoulders,axis=1),90)
        if not np.isfinite(length) or length<1:
            raise ValueError('Missing torso scale')
        descent=smooth((hips[:,1]-np.nanpercentile(hips[:,1],10))/length,1)
        directions=q[:,[1,3,4]]
        v=directions.mean(1)
        speed=smooth(abs(np.gradient(v)),3)
        risk=speed+smooth(directions.std(1),2)
        # Attenuate excess pitch during sustained hip descent and slow arm motion.
        weight=np.clip((v-25)/25,0,1)*(descent>.4)*(speed<2)
        upper=directions@np.array([.2,.2,.6])
        if mode!='uncorrected':
            upper-=.15*weight*v
        pct={'all':0,'two':2}.get(mode,5)
    else:
        raise ValueError(mode)
    # Do not remove ties at the boundary or borrow coverage from other trials.
    keep=risk<=np.sort(risk)[n-1-n*pct//100]
    return [dict(leftElbow=float(l),rightElbow=float(r),
                 **({'rightUpper':float(u)} if use else {}))
            for (l,r),u,use in zip(elbows,upper,keep)]


def replay(root,files):
    streams=[json.loads(Path(f).read_text()) for f in files]
    if len(streams)!=3 or not all(s.keys()==streams[0].keys() for s in streams):
        raise ValueError('Frame identities differ')
    result={m:{} for m in ('baseline','motion','all','two','uncorrected')}
    for name in sorted({i.rsplit('-',1)[0] for i in streams[0]}):
        track=np.load(Path(root)/'tracks'/(name+'.npz'))
        frames=track['frames']
        if not np.array_equal(frames,np.arange(0,int(track['count']),4)):
            raise ValueError('Invalid sampling')
        ids=[name+'-'+str(i) for i in frames]
        x=np.array([[sum([s[i][key] for s in streams],[]) for key in KEYS] for i in ids])
        for mode,rows in result.items():
            rows.update(zip(ids,predict(x,track['tracks'],mode),strict=True))
    assert all(rows.keys()==streams[0].keys() for rows in result.values())
    return result


if __name__=='__main__':
    for tag,root,files in [
        ('review','independent',[f'17318685423/{name}-all.json' for name in ('seqarm','limb','compact')]),
        ('development','.', ['seqarm-fold.json','limb-fold.json','compact-loo.json'])]:
        result=replay(root,files)
        Path(f'single-{tag}.json').write_text(json.dumps(result,sort_keys=True,allow_nan=False))
