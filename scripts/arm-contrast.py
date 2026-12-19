"""Anonymous temporal contrast grids. REHAB24-6, Černek et al., 13305826, CC BY-NC 4.0.
Single view, no motion-capture inputs. Never save source images to artifacts.
"""
import os,cv2,numpy as np
from remotezip import RemoteZip
from pathlib import Path
cv2.setNumThreads(1)
cam=os.environ['CAMERA']
root=Path('contrast')/cam
root.mkdir(exist_ok=True,parents=True)
suffix={'17':'Camera17-30fps.mp4','18':'Camera18-30fps-transposed.mp4'}[os.environ.get('CAMERA','17')]
with RemoteZip('https://zenodo.org/records/13305826/files/videos.zip?download=1',timeout=120) as archive:
    for name in os.environ['TRIALS'].split(','):
        file=Path('input.mp4')
        file.write_bytes(archive.read(f'Ex1/{name}-{suffix}'))
        cap=cv2.VideoCapture(str(file));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert n>0 and abs(cap.get(cv2.CAP_PROP_FPS)-30)<.1
        frames=[]
        for i in range(n):
            ok,img=cap.read()
            if not ok:raise RuntimeError('Decode error')
            if i%3:continue
            scale=min(320/img.shape[1],180/img.shape[0])
            gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            small=cv2.warpAffine(gray,np.array([[scale,0,160-img.shape[1]*scale/2],[0,scale,90-img.shape[0]*scale/2]]),(320,180))
            frames.append(cv2.GaussianBlur(small,(3,3),.8))
        cap.release();file.unlink()
        median=np.median(frames[::max(1,len(frames)//80)],0).astype('uint8')
        output=[]
        for j,f in enumerate(frames):
            base=cv2.absdiff(f,median)
            motion=cv2.max(cv2.absdiff(f,frames[max(j-2,0)]),cv2.absdiff(f,frames[min(j+2,len(frames)-1)]))
            def pool(x):
                return (cv2.resize(x,(160,90),interpolation=cv2.INTER_AREA)//8).clip(0,15)
            output.append(pool(base)+16*pool(motion))
        np.savez_compressed(root/(name+'.npz'),grids=np.stack(output),count=n)
        print(name,n,flush=True)
