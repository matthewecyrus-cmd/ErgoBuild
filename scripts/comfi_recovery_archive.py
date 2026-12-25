"""COMFI recovery access: official versions publish identical checksums for
the seven archives used here (v4 record 17223909, v5 record 18163808).
Use only range-based ZIP member extraction, never download entire archives.
Sources: https://zenodo.org/records/17223909 and https://zenodo.org/records/18163808
Published archive checksums are metadata, not a full local archive hash.
ZIP reads validate the member CRC; the reference/selection rules stay unchanged.
"""
from remotezip import RemoteZip, RemoteIOError
from zipfile import BadZipFile
import requests

CHECKSUMS={
 'mocap.zip':'a8f178033fc5046aff4ea2f3907fe871',
 'videos1.zip':'2219aa3b7afeda3738a376444ce0b40e',
 'videos2.zip':'a717ba8818ce0a09fad5d363d959a47b',
 'videos3.zip':'d3f210d771dd79e02c0e4598f26ddad3',
 'videos4.zip':'cd00663bac46ef6fbfd8309999623dbf',
 'videos5.zip':'1c1e5e1866a593fcbeebad8e055d568e',
 'videos6.zip':'cb099beeb33f4f19ce9d94dddd2d0f27',
}
RECORDS=(18163808,17223909)
# Alternate official Zenodo file-content endpoint; same published version and bytes.
SOURCES=tuple((record,url) for record in RECORDS for url in (
 'https://zenodo.org/records/{record}/files/{name}?download=1',
 'https://zenodo.org/api/records/{record}/files/{name}/content'))
class Archive:
 def __init__(self,name):
  if name not in CHECKSUMS:raise ValueError(name)
  self.name=name;self.index=-1;self.zip=None
  self._next()
 def _next(self):
  self.close()
  last=None
  while self.index+1<len(SOURCES):
   self.index+=1
   record,template=SOURCES[self.index]
   url=template.format(record=record,name=self.name)
   try:
    # Do not allow an endpoint that ignores byte ranges to initiate a huge download.
    with requests.get(url,headers={'Range':'bytes=0-0'},stream=True,timeout=(15,45)) as r:
     r.raise_for_status()
     if r.status_code!=206 or not r.headers.get('Content-Range','').startswith('bytes 0-0/'):
      raise RemoteIOError('Endpoint does not honor byte ranges')
    self.zip=RemoteZip(url,timeout=120)
    print('COMFI_ARCHIVE',self.name,record,url,'published_md5',CHECKSUMS[self.name],flush=True)
    return
   except (RemoteIOError,requests.RequestException,BadZipFile,OSError) as e:
    last=e
    print('COMFI_SOURCE_UNAVAILABLE',record,self.name,url,str(e),flush=True)
  raise RuntimeError(f'No usable official source for {self.name}') from last
 def namelist(self):
  return self.zip.namelist()
 def read(self,member):
  while True:
   try:return self.zip.read(member)
   except (RemoteIOError,requests.RequestException,BadZipFile,OSError) as e:
    print('COMFI_MEMBER_RETRY',self.name,member,str(e),flush=True)
    self._next()
 def close(self):
  if self.zip is not None:self.zip.close();self.zip=None
 def __enter__(self):return self
 def __exit__(self,*args):self.close()
def get_archive(name):return Archive(name)
