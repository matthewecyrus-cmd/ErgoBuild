"""Targeted COMFI range reads: only named SideOverhead video members.

Image features are computed before reference data is loaded. The archive
metadata must identify CC BY 4.0; no full ZIP download is permitted.
"""
from pathlib import Path
import argparse, json, tempfile, hashlib
import requests
import comfi_recovery_archive as archives
from pixel_evidence import extract, selftest

DEV=("3361","4162","4216","4279")
EVAL=("4801","4827")

def verified_records():
    allowed=[]
    for record in archives.RECORDS:
        try:
            r=requests.get(f"https://zenodo.org/api/records/{record}",timeout=25);r.raise_for_status()
            m=r.json()["metadata"]; lic=m["license"]
            if isinstance(lic,dict): lic=lic["id"]
            if str(lic).lower() not in ("cc-by-4.0","cc-by-4.0-international"):raise ValueError(f"unexpected license {lic}")
            allowed.append(record); print("LICENSE",record,lic,flush=True)
        except (ValueError,KeyError,TypeError,requests.RequestException) as e:
            print("RECORD NOT VERIFIED",record,str(e),flush=True)
    if not allowed:raise RuntimeError("No verified permissive COMFI record")
    archives.SOURCES=tuple((r,u) for r,u in archives.SOURCES if r in allowed)
    return allowed

def run(group,root,out):
    selftest()
    permitted=verified_records()
    subjects=DEV if group=="dev" else EVAL
    needed={(s,"SideOverhead",f"camera_{cam}.mp4") for s in subjects for cam in (0,2)}
    # Verify the cached inputs before any range read.
    for subject,task,file in needed:
        stem=f"{subject}-{task}-{file[-5]}"
        for d in ("arms","tracks"):
            if not (root/d/(stem+".npz")).is_file():raise FileNotFoundError(stem+"/"+d)
    out.mkdir(exist_ok=True,parents=True)
    for i in ([6] if group=="eval" else range(1,7)):
        with archives.get_archive(f"videos{i}.zip") as archive:
            names={tuple(m.split("/")[-3:]):m for m in archive.namelist() if m.endswith(".mp4")}
            for key in sorted(needed.intersection(names)):
                s,task,file=key;stem=f"{s}-{task}-{file[-5]}"
                with tempfile.TemporaryDirectory() as tmp:
                    path=Path(tmp)/"clip.mp4"
                    path.write_bytes(archive.read(names[key]))
                    extract(path,root/"arms"/(stem+".npz"),root/"tracks"/(stem+".npz"),out/(stem+".npz"))
                needed.remove(key)
        if not needed:break
    if needed:raise RuntimeError(f"missing clips {needed}")
    manifest={"group":group,"subjects":list(subjects),"task":"SideOverhead","cameras":[0,2],
              "licenses_verified_records":permitted,"source_dataset":"COMFI, Chalabi et al., https://zenodo.org/records/17223909",
              "files":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.npz"))},
              "scope":"numerical pixel descriptors only; no reference used, no frames retained"}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--group",choices=["dev","eval"],required=True);p.add_argument("--root",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();run(a.group,a.root,a.out)
