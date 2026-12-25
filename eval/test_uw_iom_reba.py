import tempfile
import unittest
from pathlib import Path
from uw_iom_reba import FIRST, LAST, load_reference, align

class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "03.txt"
        self.path.write_text("2.000e+00\n" * (LAST-FIRST+1))
        self.ref = load_reference(self.path, verify_blob=False)
        self.manifest = {"subject_id": "03", "alignment_status": "verified",
                         "alignment_evidence": "synthetic test fixture only",
                         "frames": [{"source_frame_id": i, "media_key": f"rgb/{i}.png"}
                                    for i in range(FIRST, LAST+1)]}
    def test_exact_ids(self):
        result = align(self.ref, self.manifest)
        self.assertEqual(len(result), 1105)
        self.assertEqual(result[0]["frame_id"], 41)
        self.assertEqual(result[-1]["frame_id"], 1145)
    def test_unverified(self):
        self.manifest["alignment_status"] = "unknown"
        with self.assertRaises(ValueError): align(self.ref, self.manifest)
    def test_shift(self):
        for x in self.manifest["frames"]: x["source_frame_id"] += 1
        with self.assertRaises(ValueError): align(self.ref, self.manifest)
    def test_duplicate(self):
        self.manifest["frames"][1]["source_frame_id"] = FIRST
        with self.assertRaises(ValueError): align(self.ref, self.manifest)
    def test_wrong_subject(self):
        self.manifest["subject_id"] = "04"
        with self.assertRaises(ValueError): align(self.ref, self.manifest)
    def test_wrong_length(self):
        self.path.write_text("2\n")
        with self.assertRaises(ValueError): load_reference(self.path, verify_blob=False)
    def test_nan_fractional_and_multiple_columns(self):
        for bad in ["NaN", "3.5", "2 3", "0", "16"]:
            self.path.write_text(bad + "\n" + "2\n" * (LAST-FIRST))
            with self.assertRaises(ValueError): load_reference(self.path, verify_blob=False)
    def test_pinned_blob(self):
        with self.assertRaises(ValueError): load_reference(self.path)
    def test_duplicate_media(self):
        self.manifest["frames"][1]["media_key"] = self.manifest["frames"][0]["media_key"]
        with self.assertRaises(ValueError): align(self.ref, self.manifest)

if __name__ == "__main__":
    unittest.main()
