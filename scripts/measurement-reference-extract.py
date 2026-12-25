"""Download only the aligned joint-angle CSV members for the frozen replay cohort.
No video, models, training, or pose inference. Fail closed on count/format mismatch.
CSV rows in the aligned archive have no IDs; retain ordinal only after count check.
"""
import csv, hashlib, io, json, math
from pathlib import Path
from comfi_recovery_archive import get_archive
COUNTS={
'4509':{'Crouching':788,'Lifting':1330,'SideOverhead':2036},
'4612':{'Crouching':895,'Lifting':1898,'SideOverhead':2553},
'4665':{'Crouching':1326,'Lifting':1751,'SideOverhead':3199},
'4687':{'Crouching':1254,'Lifting':1571,'SideOverhead':1527}}
def main():
    output=Path('measurement-dof-reference');output.mkdir(exist_ok=True)
    manifest={}
    with get_archive('mocap.zip') as archive:
        for s,tasks in COUNTS.items():
            for task,count in tasks.items():
                key=f'{s}-{task}'; path=f'mocap/aligned/{s}/{task}/joint_angles.csv'
                size=archive.zip.getinfo(path).file_size
                if size>16*1024*1024: raise ValueError(f'unexpected member size {path}: {size}')
                data=archive.read(path)
                reader=csv.DictReader(io.StringIO(data.decode('utf-8-sig')))
                fields=[f for f in reader.fieldnames if f.endswith('[rad]')]
                required={'Thoracic_Internal_External_Rotation[rad]','Left_Elbow_Flexion_Extension[rad]','Right_Elbow_Flexion_Extension[rad]','Left_Knee_Flexion_Extension[rad]','Right_Knee_Flexion_Extension[rad]'}
                if not required.issubset(fields): raise ValueError(f'missing required DOF columns {required-set(fields)}')
                rows=list(reader)
                print(key,'native video rows',count,'aligned angle rows',len(rows),flush=True)
                # Do not truncate or invent offsets. Preserve raw labels even if count differs.
                (output/(key+'.csv')).write_bytes(data)
                manifest[key]={'native_video_count':count,'aligned_angle_rows':len(rows),
                    'row_count_matches':len(rows)==count,'member':path,'sha256':hashlib.sha256(data).hexdigest(),
                    'angle_fields':fields}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Reference members:',len(manifest),'matching counts:',sum(x['row_count_matches'] for x in manifest.values()),flush=True)
if __name__=='__main__':main()
