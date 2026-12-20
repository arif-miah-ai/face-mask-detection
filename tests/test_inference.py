import hashlib
import json
import unittest
from src.config import MODEL_PATH, METADATA_PATH, CLASSES
from src.preprocessing import decode_image, ImageInputError
from tests.test_api import image_bytes
class ArtifactTests(unittest.TestCase):
    def test_model_integrity(self):
        m=json.loads(METADATA_PATH.read_text())
        self.assertEqual(hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),m["best_pt_sha256"])
        self.assertEqual(tuple(m["class_names"]), CLASSES)
    def test_decode(self):
        self.assertEqual(decode_image(image_bytes()).mode,"RGB")
    def test_reject_empty(self):
        with self.assertRaises(ImageInputError): decode_image(b"")
