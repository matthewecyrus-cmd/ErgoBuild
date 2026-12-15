import sys, os, json, csv, io, re
from remotezip import RemoteZip
BASE='https://zenodo.org/records/17223909/files/'
def get(name):return RemoteZip(BASE+name+'?download=1',timeout=60)
with get('mocap.zip') as z:
 names=z.namelist()
 print('MOCAP MEMBERS',len(names))
 selected=[n for n in names if '/aligned/1012/Lifting/' in n]
 print('MOCAP LIFTING FILES',selected)
 p=[n for n in selected if n.endswith('joint_center_positions.csv')]
 if len(p)!=1:raise RuntimeError('Missing unique aligned joint centers')
 print('JCP HEADER',z.read(p[0]).decode().splitlines()[0])
 print('JCP SAMPLE',z.read(p[0]).decode().splitlines()[1][:2000])
with get('videos1.zip') as z:
 names=z.namelist()
 print('VIDEO MEMBERS',len(names))
 print('VIDEO TASKS',sorted(set(n.split('/')[-2] for n in names if '/1012/' in n and n.endswith('.mp4'))))
 print('CAMERA', [n for n in names if '/1012/Lifting/' in n])
