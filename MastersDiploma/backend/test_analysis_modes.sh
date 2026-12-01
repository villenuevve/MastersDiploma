#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python3 -m py_compile backend/main.py
node --check frontend/js/app.js
node --check frontend/js/segmentationModel.js
node --check frontend/js/segmentationView.js

PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" python3 - <<'PY'
import asyncio
import io
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
from PIL import Image
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile

# Stub ML modules so this test never downloads or initializes model weights.
depth_mod = types.ModuleType("backend.depth_estimation")
depth_mod.predict_depth = lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected depth call"))
depth_mod.normalize_depth_for_visualization = lambda arr: np.zeros(arr.shape, dtype=np.uint8)
sys.modules["backend.depth_estimation"] = depth_mod

seg_mod = types.ModuleType("backend.segmentation")
seg_mod.predict_mask = lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected segmentation call"))
seg_mod.colorize_mask = lambda mask: np.zeros((*mask.shape, 3), dtype=np.uint8)
seg_mod.create_traversability_map = lambda mask, confidence: np.zeros(mask.shape, dtype=np.uint8)
seg_mod.colorize_traversability_map = lambda arr: np.zeros((*arr.shape, 3), dtype=np.uint8)
seg_mod.CITYSCAPES_COLORS = [(0, 0, 0)] * 19
sys.modules["backend.segmentation"] = seg_mod

# Keep auth dependencies inert; route behavior is tested directly with an explicit user.
auth_mod = types.ModuleType("backend.auth")
auth_mod.router = APIRouter()
auth_mod.get_current_user = lambda: None
auth_mod.require_roles = lambda *roles: (lambda: None)
sys.modules["backend.auth"] = auth_mod

# Stub postprocessing helpers; exercise route branching, artifact persistence and DB semantics.
vis_mod = types.ModuleType("backend.visualization")
vis_mod.save_mask = lambda mask, path: Path(path).write_bytes(b"mask")
vis_mod.save_class_ids = lambda mask, path: Path(path).write_bytes(b"class-ids")
vis_mod.create_overlay = lambda image, colored: image.copy()
sys.modules["backend.visualization"] = vis_mod

ob_mod = types.ModuleType("backend.obstacle_analysis")
ob_mod.analyze_obstacles = lambda mask: {
    "obstacle_summary": {}, "obstacles": [], "environment_objects": []
}
sys.modules["backend.obstacle_analysis"] = ob_mod
scene_mod = types.ModuleType("backend.scene_analysis")
scene_mod.analyze_scene = lambda mask, confidence: {}
sys.modules["backend.scene_analysis"] = scene_mod
risk_mod = types.ModuleType("backend.risk_map")
risk_mod.analyze_risk = lambda mask, confidence: {
    "risk_map": np.zeros(mask.shape, dtype=np.uint8), "statistics": {}
}
sys.modules["backend.risk_map"] = risk_mod
corridor_mod = types.ModuleType("backend.safe_corridor")
corridor_mod.analyze_safe_corridor = lambda trav, risk: {
    "visualization": np.zeros((*trav.shape, 3), dtype=np.uint8), "statistics": {}
}
sys.modules["backend.safe_corridor"] = corridor_mod

import backend.main as api
from backend.models import Dataset, Image as DBImage, Prediction, Role, User
import inspect
from fastapi.params import Form as FormParam
mode_parameter = inspect.signature(api.predict).parameters["analysis_mode"].default
assert isinstance(mode_parameter, FormParam) and mode_parameter.default == "full", mode_parameter

class FakeQuery:
    def __init__(self, dataset): self.dataset = dataset
    def filter(self, *args, **kwargs): return self
    def first(self): return self.dataset

class FakeDB:
    def __init__(self, dataset):
        self.dataset = dataset
        self.items = []
        self.next_id = 1
    def query(self, model): return FakeQuery(self.dataset)
    def add(self, obj):
        if getattr(obj, "id", None) is None:
            obj.id = self.next_id
            self.next_id += 1
        self.items.append(obj)
    def flush(self):
        for obj in self.items:
            if getattr(obj, "id", None) is None:
                obj.id = self.next_id
                self.next_id += 1
    def commit(self): pass
    def rollback(self): pass
    def close(self): pass


def image_upload(name="sample.png"):
    buf = io.BytesIO()
    Image.new("RGB", (5, 4), (20, 30, 40)).save(buf, format="PNG")
    buf.seek(0)
    return UploadFile(filename=name, file=buf)

async def call_predict(mode=None):
    tmp = Path(tempfile.mkdtemp(prefix="analysis_modes_test_"))
    (tmp / "results").mkdir()
    (tmp / "data" / "uploads").mkdir(parents=True)
    api.BASE_DIR = tmp
    api.RESULTS_DIR = tmp / "results"
    api.UPLOADS_DIR = tmp / "data" / "uploads"
    dataset = types.SimpleNamespace(id=1, is_system=True, owner_id=None)
    fake_db = FakeDB(dataset)
    api.SessionLocal = lambda: fake_db
    user = User(
        id=1, username="mode_test", email="mode_test@example.test",
        password_hash="not-used", role=Role(id=1, name="User")
    )
    kwargs = {"file": image_upload(), "current_user": user}
    if mode is not None:
        kwargs["analysis_mode"] = mode
    response = await api.predict(**kwargs)
    assert isinstance(response, JSONResponse)
    data = json.loads(response.body)
    return data, tmp, fake_db

# Depth-only: segmentation must not be called; only depth artifacts exist; DB image has no mask.
depth_calls = {"depth": 0, "seg": 0}
def fake_depth(image, return_stats=False):
    depth_calls["depth"] += 1
    arr = np.arange(20, dtype=np.float32).reshape(4, 5)
    stats = {"model": "test-depth", "device": "cpu", "inference_time_ms": 12.5,
             "width": 5, "height": 4, "depth_type": "relative"}
    return (arr, stats) if return_stats else arr
def forbidden_seg(*args, **kwargs):
    depth_calls["seg"] += 1
    raise AssertionError("segmentation must not run in depth mode")
api.predict_depth = fake_depth
api.predict_mask = forbidden_seg

data, root, db = asyncio.run(call_predict("depth"))
assert data["analysis_mode"] == "depth"
assert data["mask_file"] is None and data["overlay_file"] is None
assert data["depth_file"] and data["depth_url"]
assert depth_calls == {"depth": 1, "seg": 0}, depth_calls
image_row = next(x for x in db.items if isinstance(x, DBImage))
assert image_row.has_mask is False and image_row.mask_path is None
assert not list((root / "results").glob("*_mask.png"))
assert not list((root / "results").glob("*_overlay.png"))
assert len(list((root / "results").glob("*_depth.png"))) == 1

# Semantic-only: segmentation runs; depth model is forbidden; no depth artifacts are persisted.
def fake_mask(image, **kwargs):
    mask = np.zeros((4, 5), dtype=np.uint8)
    confidence = np.ones((4, 5), dtype=np.float32)
    uncertainty = np.zeros((4, 5), dtype=np.float32)
    stats = {"model": "test-seg", "device": "cpu", "inference_width": 5,
             "inference_height": 4, "profile": {}}
    return mask, stats, confidence, uncertainty

def forbidden_depth(*args, **kwargs):
    raise AssertionError("depth model must not run in semantic mode")
api.predict_mask = fake_mask
api.predict_depth = forbidden_depth
api.colorize_mask = lambda mask: np.zeros((*mask.shape, 3), dtype=np.uint8)
api.create_traversability_map = lambda mask, confidence: np.zeros(mask.shape, dtype=np.uint8)
api.colorize_traversability_map = lambda arr: np.zeros((*arr.shape, 3), dtype=np.uint8)
api.analyze_risk = lambda mask, confidence: {
    "risk_map": np.zeros(mask.shape, dtype=np.uint8), "statistics": {}
}
api.analyze_safe_corridor = lambda trav, risk: {
    "visualization": np.zeros((*trav.shape, 3), dtype=np.uint8), "statistics": {}
}
api.analyze_obstacles = lambda mask: {
    "obstacle_summary": {}, "obstacles": [], "environment_objects": []
}
api.analyze_scene = lambda mask, confidence: {}

data, root, db = asyncio.run(call_predict("semantic"))
assert data["analysis_mode"] == "semantic"
assert data["mask_file"] and data["overlay_file"]
assert data.get("depth_file") is None and data.get("depth_url") is None
assert not list((root / "results").glob("*_depth.png"))
assert not list((root / "results").glob("*_depth.npy"))
image_row = next(x for x in db.items if isinstance(x, DBImage))
assert image_row.has_mask is True and image_row.mask_path

# Default mode remains full: both model calls and both artifact families exist.
api.predict_mask = fake_mask
api.predict_depth = fake_depth
data, root, db = asyncio.run(call_predict("full"))
assert data["analysis_mode"] == "full"
assert data["mask_file"] and data["overlay_file"]
assert data["depth_file"] and data["depth_url"]
image_row = next(x for x in db.items if isinstance(x, DBImage))
assert image_row.has_mask is True and image_row.mask_path
assert list((root / "results").glob("*_mask.png"))
assert list((root / "results").glob("*_depth.png"))

print("BACKEND_MODE_TESTS_OK: depth bypasses segmentation; semantic bypasses depth; full preserves both; DB/artifacts verified")
PY

node <<'JS'
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const formValues = new Map();
global.window = {};
global.FormData = class { append(k, v) { formValues.set(k, v); } };
global.fetch = async (_url, options) => ({ ok: true, text: async () => JSON.stringify({ ok: true }) });
vm.runInThisContext(fs.readFileSync("frontend/js/segmentationModel.js", "utf8"));
(async () => {
  await window.SegmentationModel.predict({ name: "sample.png" }, "http://test");
  assert.strictEqual(formValues.get("analysis_mode"), "full");
  assert.strictEqual(formValues.get("file").name, "sample.png");
  console.log("FRONTEND_MODE_TEST_OK: full analysis is always sent as multipart form field");
})().catch(error => { console.error(error); process.exit(1); });
JS
