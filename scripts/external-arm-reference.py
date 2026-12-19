"""Noncommercial research check. REHAB24-6, Černek et al., Zenodo 13305826.
Retrieve aligned optical skeletons separately, with no images or predictor inputs.
"""
import requests,io,csv,json
import numpy as np
from remotezip import RemoteZip
from pathlib import Path
root='https://zenodo.org/records/13305826/files/'
def get(name):
    r=requests.get(root+name+'?download=1',timeout=60)
    r.raise_for_status()
    return r.text
names=[s.split(':')[1].strip() for s in get('joints_names.txt').splitlines() if ':' in s]
ix=[7,12,8,13,9,14,16,21,18,23,19,24]
assert [names[i] for i in ix]==[side+joint for joint in ['Arm','ForeArm','Hand','UpLeg','Foot','ToeBase'] for side in ['Left','Right']]
rows=list(csv.DictReader(io.StringIO(get('Segmentation.csv')),delimiter=';'))
d=Path('reference');d.mkdir(exist_ok=True)
with RemoteZip(root+'3d_joints.zip?download=1',timeout=120) as archive:
    for name in 'PM_000 PM_012 PM_023 PM_032 PM_039 PM_101 PM_109 PM_114 PM_122'.split():
        rr=[r for r in rows if r['video_id']==name]
        assert rr and all(r['exercise_id']=='1' and int(r['mocap_erroneous'])==0 for r in rr)
        p=np.load(io.BytesIO(archive.read(f'Ex1/{name}-30fps.npy')),allow_pickle=False)
        assert p.shape[1:]==(26,4)
        print(name,len(p),np.nanmedian(p[:,:,3]),flush=True)
        np.savez_compressed(d/(name+'.npz'),p=p[::3,ix,:3],count=len(p),person=int(rr[0]['person_id']),intervals=np.array([[int(r['first_frame']),int(r['last_frame'])] for r in rr]))
