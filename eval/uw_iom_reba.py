"""Fail-closed UW-IOM subject 03 reference loader (offline validation only)."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

SUBJECT = "03"
FIRST, LAST = 41, 1145
SOURCE_COMMIT = "0153eb9fa0da3272a3e964cf67216ccf41b7bebc"
SOURCE_BLOB = "592679cca398166285c8909724ec2fb73bfd707a"

def load_reference(path: Path, *, verify_blob: bool = True) -> dict[int, int]:
    raw = path.read_bytes()
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if verify_blob and blob != SOURCE_BLOB:
        raise ValueError("Reference bytes differ from pinned author file")
    rows = raw.decode("ascii").splitlines()
    if len(rows) != LAST - FIRST + 1:
        raise ValueError(f"Expected {LAST-FIRST+1} rows; got {len(rows)}")
    result = {}
    for frame, row in enumerate(rows, FIRST):
        if len(row.split()) != 1:
            raise ValueError(f"Expected exactly one score at source frame {frame}")
        score = float(row)
        if not math.isfinite(score) or not score.is_integer() or not 1 <= score <= 15:
            raise ValueError(f"Invalid REBA score at source frame {frame}")
        result[frame] = int(score)
    return result

def align(reference: dict[int, int], manifest: dict) -> list[dict]:
    """Manifest must establish source IDs independently of scores.
    Never estimate offset from correlation, row count, or lowest error.
    """
    if manifest.get("subject_id") != SUBJECT:
        raise ValueError("Wrong subject")
    if manifest.get("alignment_status") != "verified":
        raise ValueError("Frame numbering not independently verified")
    if not isinstance(manifest.get("alignment_evidence"), str) or not manifest["alignment_evidence"].strip():
        raise ValueError("Missing source evidence")
    frames = manifest.get("frames")
    if not isinstance(frames, list):
        raise ValueError("Missing frame manifest")
    seen = {}
    media_keys = set()
    for row in frames:
        frame = row.get("source_frame_id")
        key = row.get("media_key")
        if type(frame) is not int or frame in seen:
            raise ValueError("Invalid or duplicate source frame ID")
        if not isinstance(key, str) or not key or key in media_keys:
            raise ValueError("Missing or duplicate media identity")
        seen[frame] = key
        media_keys.add(key)
    missing = reference.keys() - seen.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} reference frames; no partial alignment")
    return [{"subject_id": SUBJECT, "frame_id": frame, "media_key": seen[frame],
             "reference_reba": score} for frame, score in reference.items()]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ref = load_reference(args.reference)
    report = {"subject_id": SUBJECT, "source_commit": SOURCE_COMMIT,
              "source_blob": SOURCE_BLOB, "label_count": len(ref),
              "declared_first_frame": FIRST, "declared_last_frame": LAST,
              "score_histogram": dict(sorted(Counter(ref.values()).items())),
              "reference_type": "published pose-derived REBA proxy; not expert ground truth",
              "status": "blocked_unverified_media_alignment",
              "aligned_frames": 0}
    if args.manifest:
        aligned = align(ref, json.loads(args.manifest.read_text()))
        report.update(status="aligned_proxy_only", aligned_frames=len(aligned))
        # No raw third-party scores or images written to the report.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if report["status"] != "aligned_proxy_only":
        raise SystemExit(2)

if __name__ == "__main__":
    main()
