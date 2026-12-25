"""Recover only two aligned COMFI joint-angle files for archived full landmarks."""
import csv,hashlib,io,json
from pathlib import Path
from comfi_recovery_archive import get_archive
def main():
    root=Path('head-hand-reference');root.mkdir(exist_ok=True)
    manifest={}
    required=[f'{s}_{v}[rad]' for s in ('Left','Right') for v in ('Wrist_Flexion_Extension','Wrist_Radial_Ulnar_Deviation','Elbow_Pronation_Supination','Clavicle_Elevation_Depression')]
    required += [f'Cervical_{v}[rad]' for v in ('Flexion_Extension','Lateral_Bending','Internal_External_Rotation')]
    with get_archive('mocap.zip') as a:
        for task,count in [('Crouching',689),('SideOverhead',2644)]:
            member=f'mocap/aligned/4827/{task}/joint_angles.csv'
            assert a.zip.getinfo(member).file_size<16*1024*1024
            b=a.read(member);reader=csv.DictReader(io.StringIO(b.decode('utf-8-sig')))
            assert set(required)<=set(reader.fieldnames)
            n=sum(1 for _ in reader);assert n==count,(task,n,count)
            (root/f'{task}.csv').write_bytes(b)
            manifest[task]={'member':member,'count':n,'sha256':hashlib.sha256(b).hexdigest(),'fields':required}
            print(task,n,'matched native frames',flush=True)
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
