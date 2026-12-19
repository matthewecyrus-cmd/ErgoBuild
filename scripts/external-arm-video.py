"""Extract single-view pixel and world tracks. No reference data is opened."""
from pathlib import Path
import json,os,hashlib,zipfile,contextlib
import cv2,numpy as np
import mediapipe as mp

from mediapipe.tasks.python import vision,BaseOptions
cv2.setNumThreads(1)
root=Path('tracks')
root.mkdir(exist_ok=True)
ids=[11,12,13,14,15,16,23,24,25,26,27,28,29,30,31,32]
def model():
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path='pose.task'),
        running_mode=vision.RunningMode.VIDEO,num_poses=1,
        min_pose_detection_confidence=.3,min_pose_presence_confidence=.3,min_tracking_confidence=.3))
def body(net,frame,i,flip):
    rgb=cv2.cvtColor(cv2.flip(frame,1) if flip else frame,cv2.COLOR_BGR2RGB)
    out=net.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),round(1000*i/30))
    result=np.full((len(ids),7),np.nan,np.float32)
    if out.pose_landmarks and out.pose_world_landmarks:
        for j,idx in enumerate(ids):
            k=ids[j^int(flip)]
            a=out.pose_landmarks[0][k];b=out.pose_world_landmarks[0][k]
            result[j]=[(1-a.x if flip else a.x)*rgb.shape[1],a.y*rgb.shape[0],a.z*rgb.shape[1],
                       -b.x if flip else b.x,b.y,b.z,min(a.visibility,b.visibility)]
    return result

"""Second 2D estimate with palm landmarks. Crop uses only the existing single-camera track."""
from pathlib import Path
import json,os,hashlib,zipfile
import cv2,numpy as np,onnxruntime as ort

cv2.setNumThreads(1)
root=Path('research');root.mkdir(exist_ok=True)
with zipfile.ZipFile('model.zip') as z:
    raw=z.read(next(k for k in z.namelist() if k.endswith('.onnx')))
(root/'model.sha256').write_text(hashlib.sha256(raw).hexdigest())
opts=ort.SessionOptions();opts.intra_op_num_threads=2
net=ort.InferenceSession(raw,opts,providers=['CPUExecutionProvider'])
input_name=net.get_inputs()[0].name
def palms(frame,pts):
    good=pts[(pts[:,:,6]>.25)&np.isfinite(pts[:,:,0]),:2]
    if len(good)<6:return np.full((50,3),np.nan)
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
    return np.column_stack([p,confidence])[[*range(5,13),*range(91,133)]]
assert palms(np.zeros((384,288,3),np.uint8),np.ones((2,16,7))).shape==(50,3)

# Research evaluation only. REHAB24-6, Černek et al., Zenodo 13305826, CC BY-NC 4.0.
# First Exercise 1 video per person, one camera at a time. No reference inputs.
from remotezip import RemoteZip
assert hashlib.sha256(raw).hexdigest()=='8cfecfc2226d8e14b510c2fd28442226c518b4d60690535753187877411d4005'
suffix={'17':'Camera17-30fps.mp4','18':'Camera18-30fps-transposed.mp4'}[os.environ.get('CAMERA','17')]
with RemoteZip('https://zenodo.org/records/13305826/files/videos.zip?download=1',timeout=120) as archive:
    for name in os.environ['TRIALS'].split(','):
        file=Path('input.mp4')
        file.write_bytes(archive.read(f'Ex1/{name}-{suffix}'))
        cap=cv2.VideoCapture(str(file));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert n>0 and abs(cap.get(cv2.CAP_PROP_FPS)-30)<.1
        a=[];b=[]
        with model() as direct, model() as flipped:
            for i in range(n):
                ok,img=cap.read()
                if not ok:raise RuntimeError(f'{name} failed to decode frame {i}')
                if i%3:continue
                scale=min(1280/img.shape[1],720/img.shape[0])
                img=cv2.warpAffine(img,np.array([[scale,0,640-img.shape[1]*scale/2],[0,scale,360-img.shape[0]*scale/2]]),(1280,720))
                pair=np.stack([body(direct,img,i,False),body(flipped,img,i,True)])
                b.append(pair);a.append(palms(img,pair))
        cap.release();file.unlink()
        np.savez_compressed(root/(name+'.npz'),a=np.array(a,'f'),b=np.array(b,'f'),frames=np.arange(0,n,3),count=n)
        print(name,n,len(a),flush=True)
