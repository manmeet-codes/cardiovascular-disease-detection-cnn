from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
from werkzeug.datastructures import MultiDict

import app
from clinical import FEATURES


class PredictionTests(TestCase):
    def setUp(self):
        self.client = app.app.test_client()
        self.form = dict(
            age=48, height=172, weight=70.5, gender=2, ap_hi=120, ap_lo=80,
            cholesterol=1, gluc=2, smoke=0, alco=0, active=1,
        )

    def test_clinical_feature_alignment(self):
        with patch("app.clinical_model") as load:
            load.return_value.predict.return_value = [1]
            response = self.client.post("/", data=self.form)
            self.assertEqual(response.status_code, 200)
            frame = load.return_value.predict.call_args.args[0]
            self.assertEqual(frame.columns.tolist(), FEATURES)
            self.assertEqual(frame.iloc[0].to_dict(), self.form)
            self.assertEqual(frame.columns[:4].tolist(), ["age", "gender", "height", "weight"])

    def test_invalid_clinical_data(self):
        for invalid in [{"age": "nan"}, {"weight": "inf"}, {"gender": 1.5}, {"active": 3},
                        {"ap_hi": -1}, {"ap_lo": 120}, {"ap_hi": 16020}, {"gluc": ""}]:
            with self.subTest(invalid=invalid):
                self.assertEqual(self.client.post("/", data=self.form | invalid).status_code, 400)
        self.assertEqual(self.client.post("/", data={}).status_code, 400)
        duplicate = MultiDict(self.form)
        duplicate.add("age", 90)
        self.assertEqual(self.client.post("/", data=duplicate).status_code, 400)

    def test_ecg_input_and_class_order(self):
        image = BytesIO()
        Image.new("RGB", (512, 256), "white").save(image, format="PNG")
        image.seek(0)
        with patch("app.cnn_model") as load:
            model = load.return_value
            model.return_value.numpy.return_value = np.array([[0.1, 0.2, 0.6, 0.1]])
            response = self.client.post("/", data={"image": (image, "report.png")})
            self.assertEqual(response.status_code, 200)
            self.assertIn(b"<strong>MI</strong>", response.data)
            pixels = model.call_args.args[0]
            self.assertEqual(pixels.shape, (1, 128, 256, 3))
            self.assertEqual(pixels.max(), 255)
            self.assertFalse(model.call_args.kwargs["training"])

    def test_bad_uploads(self):
        for content in [b"", b"bad image"]:
            response = self.client.post("/", data={"image": (BytesIO(content), "file.jpg")})
            self.assertEqual(response.status_code, 400)
        oversized = self.client.post("/", data=b"x" * (8 * 1024**2 + 1), content_type="image/jpeg")
        self.assertEqual(oversized.status_code, 413)
        mixed = self.form | {"image": (BytesIO(b"test"), "report.png")}
        self.assertEqual(self.client.post("/", data=mixed).status_code, 400)
