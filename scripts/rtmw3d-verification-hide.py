"""Remove every reference angle from the browser-served benchmark directory."""
import hashlib,json
from pathlib import Path
p=Path('benchmark-work/manifest.json');d=json.loads(p.read_text())
excluded={'1012','1118','1508','1602'}
assert d['split']=='verification' and len(set(d['subjects']))==4 and not set(d['subjects'])&excluded
assert len(d['frames'])==288 and len({r['id'] for r in d['frames']})==288
private=Path('verification-private');private.mkdir(exist_ok=True)
(private/'reference.json').write_text(json.dumps(d,indent=2,allow_nan=False))
for r in d['frames']:
 assert r['subject'] in d['subjects'] and r['expected']
 del r['expected']
p.write_text(json.dumps(d,indent=2,allow_nan=False))
print('REFERENCE_SHA256',hashlib.sha256((private/'reference.json').read_bytes()).hexdigest(),flush=True)
