"""Second 2D estimate with palm landmarks. Crop uses only the existing single-camera track."""
from pathlib import Path
import json,os,hashlib,zipfile
import cv2,numpy as np,onnxruntime as ort
from comfi_recovery_archive import get_archive
cv2.setNumThreads(1)
full133=os.environ.get('COMFI_ARM_FULL133')=='1'
targeted=os.environ.get('COMFI_ARM_TARGETED')=='1'
if targeted and (not full133 or os.environ.get('SUBJECTS')!='4827'):
    raise ValueError('Targeted replay requires COMFI_ARM_FULL133=1 and SUBJECTS=4827')
root=Path('arms133' if full133 else 'arms');root.mkdir(exist_ok=True)
selected=list(range(133)) if full133 else [*range(5,13),*range(91,133)]
with zipfile.ZipFile('model.zip') as z:
    raw=z.read(next(k for k in z.namelist() if k.endswith('.onnx')))
(root/'model.sha256').write_text(hashlib.sha256(raw).hexdigest())
opts=ort.SessionOptions();opts.intra_op_num_threads=2
net=ort.InferenceSession(raw,opts,providers=['CPUExecutionProvider'])
input_name=net.get_inputs()[0].name
def sample(frame,pts):
    good=pts[(pts[:,:,6]>.25)&np.isfinite(pts[:,:,0]),:2]
    if len(good)<6:return np.full((len(selected),3),np.nan)
    lo,hi=good.min(0),good.max(0)
    span=max((hi[1]-lo[1])*1.47,(hi[0]-lo[0])*1.7,40.)
    center=(lo+hi)/2
    center[1]-=.065*span
    scale=384/span
    mat=np.array([[scale,0,144-center[0]*scale],[0,scale,192-center[1]*scale]])
    img=cv2.warpAffine(frame,mat,(288,384)).astype('f')
    img=(img-[103.53,116.28,123.675])/[57.375,57.12,58.395]
    res=net.run(None,{input_name:img.transpose(2,0,1)[None].astype('f')})
    x,y=sorted(res,key=lambda v:v.shape[-1])
    assert x.shape[1:]==(133,576) and y.shape[1:]==(133,768)
    p=np.stack([x[0].argmax(1)/2,y[0].argmax(1)/2],1)
    p=(p-[144,192])/scale+center
    confidence=np.minimum(x[0].max(1),y[0].max(1))
    return np.column_stack([p,confidence])[selected]
assert sample(np.zeros((384,288,3),np.uint8),np.ones((2,16,7))).shape==(len(selected),3)
def extract(source,member,stem):
    p=Path('trial.mp4');p.write_bytes(source.read(member))
    prior=np.load('tracks/'+stem+'.npz',allow_pickle=False)
    a=prior['tracks']
    if not np.array_equal(prior['frames'],np.arange(0,int(prior['count']),4)):
        raise RuntimeError('Cached frame alignment mismatch '+stem)
    cap=cv2.VideoCapture(str(p));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert n==int(prior['count']) and abs(cap.get(cv2.CAP_PROP_FPS)-40)<.1
    tracks=[]
    for i in range(n):
        ok,img=cap.read()
        if not ok:raise RuntimeError(stem)
        if i%4==0:tracks.append(sample(img,a[i//4]))
    cap.release();p.unlink()
    data=np.array(tracks,'f')
    assert len(data)==len(a)
    np.savez_compressed(root/(stem+'.npz'),tracks=data,frames=prior['frames'])
    print('ARM',stem,n,np.nanmedian(data[:,:8,2]),flush=True)
subjects=os.environ['SUBJECTS'].split(',')
needed={(s,t,f'camera_{c}.mp4') for s in subjects for t in (('SideOverhead',) if targeted else ('Crouching','Lifting','SideOverhead')) for c in (0,2)}
for i in ([6] if targeted else range(1,7)):
    with get_archive(f'videos{i}.zip') as archive:
        names={tuple(m.split('/')[-3:]):m for m in archive.namelist() if m.endswith('.mp4')}
        for key in sorted(needed.intersection(names)):
            s,t,name=key
            extract(archive,names[key],s+'-'+t+'-'+name[-5])
            needed.remove(key)
    if not needed:break
assert not needed,needed

