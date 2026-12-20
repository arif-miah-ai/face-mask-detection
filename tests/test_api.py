import base64
import io
import unittest
from PIL import Image
from fastapi.testclient import TestClient
from api.main import create_app
from api.schemas import Detection
from src.config import MAX_UPLOAD

class FakeDetector:
    def predict(self, image, confidence):
        return [Detection(class_id=0,class_name="with_mask",confidence=.9,bbox_xyxy=(1,1,10,10))], 12.3

def image_bytes():
    b=io.BytesIO()
    Image.new("RGB",(20,20),"white").save(b,"PNG")
    return b.getvalue()

class APIContractTests(unittest.TestCase):
    def test_health(self):
        with TestClient(create_app(FakeDetector)) as c:
            self.assertEqual(c.get("/health").json()["status"],"ok")
    def test_predict_and_annotated_image(self):
        with TestClient(create_app(FakeDetector)) as c:
            r=c.post("/predict",files={"file":("sample.png",image_bytes(),"image/png")},data={"confidence":.4})
            self.assertEqual(r.status_code,200,r.text)
            result=r.json()
            self.assertEqual(result["counts"]["with_mask"],1)
            self.assertEqual(result["total_detections"],1)
            self.assertEqual(result["confidence_threshold"],.4)
            with Image.open(io.BytesIO(base64.b64decode(result["annotated_image_base64"]))) as im:
                self.assertEqual(im.size,(20,20))
    def test_json_only(self):
        with TestClient(create_app(FakeDetector)) as c:
            r=c.post("/predict",files={"file":("sample.png",image_bytes())},data={"include_image":"false"})
            self.assertEqual(r.status_code,200)
            self.assertIsNone(r.json()["annotated_image_base64"])
    def test_invalid_image(self):
        with TestClient(create_app(FakeDetector)) as c:
            self.assertEqual(c.post("/predict",files={"file":("bad.jpg",b"not an image")}).status_code,400)
    def test_invalid_threshold(self):
        with TestClient(create_app(FakeDetector)) as c:
            self.assertEqual(c.post("/predict",files={"file":("sample.png",image_bytes())},data={"confidence":2}).status_code,422)
    def test_oversized(self):
        with TestClient(create_app(FakeDetector)) as c:
            self.assertEqual(c.post("/predict",files={"file":("big.png",b"x"*(MAX_UPLOAD+1))}).status_code,413)
