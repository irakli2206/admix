"""Conversion contract for Kvali. No personal files or external model required."""
import gzip
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import k36_g25, open_g25
from app.routers.conversion import require_internal_api_key, router


class ConversionTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[require_internal_api_key] = lambda: None
        self.client = TestClient(app)
        self.projector = self.enterContext(patch.object(open_g25, "_projector")).return_value
        self.projector.project.return_value = SimpleNamespace(
            coordinates=[0.1234567] * 25, unscaled=[0.01234567] * 25,
            profile="MyHeritage v2", native=100000,
        )

    def post(self, suffix="", raw=b"# synthetic", **fields):
        return self.client.post("/raw-to-g25" + suffix, files={"file": ("kit.txt", raw)}, data=fields)

    def stream(self):
        result = self.post("/stream")
        self.assertEqual(result.status_code, 200)
        return json.loads(result.text.strip().split("data: ")[-1])

    def test_frontend_contract(self):
        for payload in [self.post().json(), self.stream()["result"]]:
            self.assertEqual(payload["engine"], "openg25")
            self.assertEqual(payload["g25_coordinates"], [0.1234567] * 25)
            self.assertEqual(payload["g25_unscaled"], [0.01234567] * 25)
            self.assertEqual(payload["vahaduo_format"], "kit" + ",0.1234567" * 25)
            self.assertNotIn("k36_results", payload)

    def test_invalid_input(self):
        self.projector.project.side_effect = ValueError("Too few matching markers.")
        with patch.object(k36_g25, "builtin_raw_to_k36_available", return_value=True), \
             patch("admix_fraction.admix_fraction", side_effect=ValueError("no overlap")):
            for engine in ("openg25", "k36"):
                self.assertEqual(self.post(engine=engine).status_code, 422)
            event = self.stream()
            self.assertTrue(event["done"])
            self.assertIn("error", event)
            self.assertNotIn("result", event)

    def test_fallback_and_explicit_k36(self):
        self.projector.project.side_effect = ValueError("Unusual heterozygosity.")
        with patch.object(k36_g25, "builtin_raw_to_k36_available", return_value=True), \
             patch.object(k36_g25, "run_builtin_raw_to_k36", return_value={"test": 100}), \
             patch.object(k36_g25, "k36_vector_from_dict"), \
             patch.object(k36_g25, "k36_to_g25", return_value=[.1234567]*25):
            result = self.post().json()
            self.assertEqual(result["fallback_from"], "openg25")
            self.assertEqual(result["engine"], "k36")
            self.assertEqual(result["g25_coordinates"], [.123457]*25)
            self.assertNotIn("fallback_from", self.post(engine="k36").json())
            self.projector.project.assert_called_once()

    def test_reject_corrupt_or_conflicting_input(self):
        for raw in (b"broken", gzip.compress(b"kit")[:-3]):
            self.assertEqual(self.post(raw=raw, compressed="true").status_code, 422)
        self.projector.project.assert_not_called()
        self.projector.project.side_effect = ValueError("Conflicting calls or incompatible alleles.")
        with patch.object(k36_g25, "run_builtin_raw_to_k36") as k36:
            self.assertEqual(self.post().status_code, 422)
            k36.assert_not_called()
