"""Fail closed for unreviewed model artifacts; CPU smoke test is required by caller.
This is an evidence gate, not an automated legal determination.
"""
import hashlib,json
from pathlib import Path

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def approve(model_id, weights, license_evidence, manifest=None):
    manifest=Path(manifest or Path(__file__).with_name('benchmark-model-gate.json'))
    data=json.loads(manifest.read_text())
    record=data.get('approvedModels',{}).get(model_id)
    if data.get('policyVersion')!=1 or not record:
        raise RuntimeError('Model not approved for CPU/license benchmark')
    if not all(record.get(k) is True for k in ('checkpointLicenseReviewed','trainingDataReviewed','cpuRequired')):
        raise RuntimeError('Incomplete model license or CPU review')
    if record.get('license') not in ('Apache-2.0','MIT','BSD-3-Clause','BSD-2-Clause','CC0-1.0','CC-BY-4.0'):
        raise RuntimeError('Nonpermissive or unreviewed weights license')
    if not all(record.get(k) for k in ('modelCard','licenseEvidence','officialDocumentation','trainingDataEvidence','reviewedUse','benchmarkDataset','cpuRuntime')):
        raise RuntimeError('Missing license provenance')
    if Path(weights).stat().st_size!=record['weightsBytes'] or sha(weights)!=record['weightsSha256']:
        raise RuntimeError('Weights do not match reviewed artifact')
    if sha(license_evidence)!=record['licenseEvidenceSha256']:
        raise RuntimeError('License evidence does not match reviewed artifact')
    return dict(modelId=model_id,policyVersion=1,**record)
