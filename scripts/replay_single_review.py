"""Run from an empty directory containing the numbered GitHub artifact ZIPs."""
from pathlib import Path
import hashlib,zipfile,sys,subprocess,os

archives={
  "17261691774": {
    "run": 50370235837,
    "sha256": "c77548e15bcc855834caa7f2567b4a1f04cdc9ad26ee58e1dccf7da414ff5083",
    "dir": "tracks"
  },
  "17261355679": {
    "run": 50370235837,
    "sha256": "1144e8f2b43e4adb86db263b6e1bb8ec6ce632ce961c8a70551973b9929ad780",
    "dir": "tracks"
  },
  "17259808373": {
    "run": 50370235837,
    "sha256": "a049095564fbe152d4b2f2da92e2d7630569589ad4b8c7a50cd6b94ecdf26b46",
    "dir": "tracks"
  },
  "17259429570": {
    "run": 50370235837,
    "sha256": "bf4e5f5c2f4b5826a6cb6aa0aa84098f417a10575778161997ce7398b54fe5b1",
    "dir": "tracks"
  },
  "17271046937": {
    "run": 50390577993,
    "sha256": "205cd9099ffc947c8b4cab51d35fcca8d92e84b60aef68eb46b6572e060cb65c",
    "dir": "arms"
  },
  "17269857867": {
    "run": 50390577993,
    "sha256": "4c617af0c8f6a51a56b58f9ed7c6597615e5d3e866bd817837c8444a459737cc",
    "dir": "arms"
  },
  "17269737036": {
    "run": 50390577993,
    "sha256": "b12273d4cdbafb706667ab5cf722a18214ce34de4c7a0c682acf918c139cd529",
    "dir": "arms"
  },
  "17269549785": {
    "run": 50390577993,
    "sha256": "248a4ccb0810ad145dadf3d46e108b4e8ed6d1f46e7687e69c90196c39a10dde",
    "dir": "arms"
  },
  "17270374341": {
    "run": 50398280375,
    "sha256": "62ef11d886625d06f68e7585337acd44b5d07246f437adc9d145e4f80084ed07",
    "dir": "independent"
  },
  "17271891985": {
    "run": 50398516335,
    "sha256": "c3d621a28fe1f447a280c88bb87b5dab57a242169135821f460434174e7d21cc",
    "dir": "independent"
  },
  "17271531422": {
    "run": 50397873340,
    "sha256": "4d7876eeb47fcdc2074c546f65bc3848efef6f1da80f2cc5bc94a60ba09eeb6b",
    "dir": "geometry"
  },
  "17318685423": {
    "run": 50508710418,
    "sha256": "dec95e06f99f3935cc7ce0b9c344e9414a012cd1a3ffa9a84cbcdae0328e392c",
    "dir": "17318685423"
  },
  "17317319618": {
    "run": 50508710418,
    "sha256": "4c491959823b6a4ea7d43007952ff7ecbf548f4f68db31137620e110cbb60442",
    "dir": "."
  },
  "17272089170": {
    "run": 50400343854,
    "sha256": "4f696ecaf85b176600c03b3e1f25287565cdb2135355fd563c0d2c3594edc8e7",
    "dir": "independent"
  }
}

if __name__=='__main__':
    for number,meta in archives.items():
        path=Path(number+'.zip')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['sha256']:
            raise ValueError(f'Artifact {number} did not match run {meta["run"]}')
        with zipfile.ZipFile(path) as z:
            for file in z.namelist():
                if file.endswith(('.npz','.json')):
                    z.extract(file,meta['dir'])
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1')
    for command in ['seqarm-replay.py . fold','limb-replay.py . fold','compact_arm.py . loo',
                    'single_arm_review.py','score_single_review.py']:
        script,*args=command.split()
        subprocess.run([sys.executable,str(Path(__file__).resolve().with_name(script)),*args],
                       env=env,check=True)
