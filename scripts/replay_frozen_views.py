"""After replay_single_review.py, restore extra numbered artifacts and run frozen checks."""
import hashlib,json,os,subprocess,sys,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    manifest=json.loads((HERE.parent/'validation'/'frozen-artifacts.json').read_text())
    from replay_single_review import archives
    for number,meta in archives.items():
        if meta['dir']!='independent':
            continue
        file=Path(number+'.zip')
        if hashlib.sha256(file.read_bytes()).hexdigest()!=meta['sha256']:
            raise ValueError(number)
        with zipfile.ZipFile(file) as z:
            for name in ('arms/model.sha256','tracks/model.sha256'):
                z.extract(name,'independent')
    groups=['control','views','activities']
    if '--external' in sys.argv:
        groups.extend(['research','alternate'])
    for name,spec in manifest.items():
        if spec['folder'] in ('research','alternate','reference') and '--external' not in sys.argv:
            continue
        file=Path(name+'.zip')
        if hashlib.sha256(file.read_bytes()).hexdigest()!=spec['sha256']:
            raise ValueError(name)
        with zipfile.ZipFile(file) as z:
            for entry in z.namelist():
                if entry.endswith(('.npz','.sha256','.json')):
                    z.extract(entry,spec['folder'])
    for script in ['frozen_view_predict.py','frozen_view_score.py']:
        subprocess.run([sys.executable,str(HERE/script),*groups],check=True,
                       env=dict(os.environ,OPENBLAS_NUM_THREADS='1'))
    if '--external' in sys.argv:
        subprocess.run([sys.executable,str(HERE/'frozen_support_check.py')],check=True)
    for g in groups:
        name='frozen-'+g+'-scores.json'
        old=json.loads((HERE.parent/'validation'/name).read_text())
        new=json.loads(Path(name).read_text())
        if old!=new:
            raise ValueError('Check environment and model files for '+g)
        print(g,'predictions and scores match')
