"""Run in the same data directory as replay_frozen_views.py. CPU only."""
import hashlib,json,os,subprocess,sys,zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent


def unpack(manifest):
    for name,source in manifest.items():
        file=Path(str(source['id'])+'.zip')
        if hashlib.sha256(file.read_bytes()).hexdigest()!=source['sha256']:
            raise ValueError(f'Archive digest failed for {name}')
        with zipfile.ZipFile(file) as z:
            for entry in z.namelist():
                if entry.endswith(('.npz','.sha256')):
                    z.extract(entry,name)


def run(*args):
    subprocess.run([sys.executable,str(HERE/args[0]),*args[1:]],check=True,
                   env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))


if __name__=='__main__':
    from replay_single_review import archives
    for number,meta in archives.items():
        if meta['dir'] not in ('arms','tracks'):
            continue
        archive=Path(number+'.zip')
        if hashlib.sha256(archive.read_bytes()).hexdigest()!=meta['sha256']:
            raise ValueError(number)
        with zipfile.ZipFile(archive) as z:
            data=z.read('model.sha256')
            dest=Path(meta['dir'])/'model.sha256'
            if dest.exists() and dest.read_bytes()!=data:
                raise ValueError('Inconsistent detector hashes')
            dest.write_bytes(data)
    unpack(json.loads((HERE.parent/'validation'/'expanded-inputs.json').read_text()))
    for mode,extra in [('matched','base'),('expanded','extra')]:
        run('expanded_train.py','cache',extra)
        for model in ('compact','limb','seqarm'):
            run('expanded_train.py',model,mode)
        run('expanded_eval.py',mode)
    run('expanded_eval.py','score')
