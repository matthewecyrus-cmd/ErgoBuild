"""Measure how much the image gate contributes on familiar side views."""
import json
from score_occlusion import score,fit
from pathlib import Path

if __name__=='__main__':
    original=json.loads(Path('arm-occlusion.json').read_text())['18']
    gated=score('alternate',fit(),18,contrast=True)
    output={}
    for group,row in original['metrics'].items():
        output[group]={'baseline':row['motionBase']['rightUpper'],
                       'withoutContrastGate':row['occlusion']['rightUpper'],
                       'withContrastGate':gated['metrics'][group]['occlusion']['rightUpper']}
    Path('contrast-ablation.json').write_text(json.dumps(output,indent=2,allow_nan=False))
