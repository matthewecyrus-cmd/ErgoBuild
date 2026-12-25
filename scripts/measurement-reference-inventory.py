"""Inventory reference fields for the missing joint measurements. No videos.
Read only one task's aligned CSV members; refuse unexpectedly large members."""
import csv,io,json
from pathlib import Path
from comfi_recovery_archive import get_archive
subject='4827'
task='SideOverhead'
prefix=f'mocap/aligned/{subject}/{task}/'
with get_archive('mocap.zip') as archive:
    names=archive.namelist()
    selected=[n for n in names if n.startswith(prefix) and not n.endswith('/')]
    if not selected: raise RuntimeError('No aligned task members')
    other=[n for n in names if f'/{subject}/{task}/' in n and not n.endswith('/') and n not in selected]
    result={'subject':subject,'task':task,'aligned_members':selected,'other_task_members':other,'file_types':sorted(set(Path(n).suffix for n in names if not n.endswith('/'))),'csv_headers':{}}
    for member in selected:
        if not member.lower().endswith('.csv'):continue
        size=archive.zip.getinfo(member).file_size
        if size>32*1024*1024:continue
        data=archive.read(member)
        header=next(csv.reader(io.StringIO(data.decode('utf-8-sig'))))
        result['csv_headers'][member]={'columns':header,'size_bytes':size}
    print(json.dumps(result,indent=2),flush=True)
    Path('measurement-reference-inventory.json').write_text(json.dumps(result,indent=2))
