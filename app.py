"""TriNet-DR on Vercel: a small web API that runs the converted (ONNX) model.

    POST /api/predict   body = one JPG/PNG photo  ->  JSON: the grade, the probability of each grade, a preview picture
    GET  /api/health    ->  JSON: is the model connected / already loaded?
    GET  /              ->  the web page public/index.html (Vercel serves it from its CDN; this route is only a fallback)

The photo preprocessing below is copied unchanged from trinet_dr.py (the notebook), so a photo is prepared exactly the way
the model was trained. The model itself is NOT part of this project: it is a ~250 MB file (trinet_dr.onnx, made by
export_onnx.py in Colab). This server downloads it from the link in the MODEL_URL setting the first time it is needed and
then keeps it in memory, so the first photo after a quiet period is slow and the next ones are fast.

This is a student research demo, NOT a medical device.
"""
import os

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(40_000_000))       # refuse absurdly large pictures (set before cv2 loads)

import base64
import threading
import time
import urllib.request

import cv2
import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request, send_file
from werkzeug.exceptions import HTTPException

# =====================================================================================================
# COPIED FROM THE NOTEBOOK (trinet_dr.py) by a script, so it is identical to what you trained.
# If you changed IMG_SIZE, CLAHE_CLIP or CLAHE_TILE in the notebook's Step 2, change the same line here.
# (The photo size the model expects is read from the model file itself.)
# =====================================================================================================
# ---- copied from the notebook: Step 2 - Settings ----
NATIVE_SIZE = 256              # size of the photos as stored in that dataset
IMG_SIZE = 380                 # paper: 380 x 380 (EfficientNet-B4's natural size). Smaller = faster, less memory
CLAHE_CLIP = 2.0               # not in paper: CLAHE contrast limit (a common default)
CLAHE_TILE = 8                 # not in paper: CLAHE works on an 8 x 8 grid of tiles (a common default)


# ---- copied from the notebook: Step 4 - Grade names ----
GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]


# ---- copied from the notebook: Step 7 - Preprocessing ----
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_fundus(rgb, size):
    """Resize -> stretch brightness to the full range (paper's Eq. 1) -> CLAHE. Returns a size x size x 3 uint8 photo."""
    if rgb.shape[0] != size or rgb.shape[1] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_CUBIC)
    x = rgb.astype(np.float32)
    lo, hi = float(x.min()), float(x.max())
    x = (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
    rgb = np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)
    lightness, a_ch, b_ch = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB))      # CLAHE only on the lightness channel
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(CLAHE_TILE, CLAHE_TILE))
    return cv2.cvtColor(cv2.merge((clahe.apply(lightness), a_ch, b_ch)), cv2.COLOR_LAB2RGB)


def to_model_input(rgb):
    """uint8 photo (H, W, 3) -> float32 array (3, H, W) with ImageNet normalisation."""
    x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))

# =====================================================================================================
# From here on: the web API itself.
# =====================================================================================================
MODEL_URL_SETTING = "MODEL_URL"          # name of the Vercel environment variable that holds the link to trinet_dr.onnx
MAX_PHOTO_BYTES = 4_400_000              # Vercel itself refuses bigger request bodies (about 4.5 MB)
UNSURE_BELOW = 0.5                       # below this top probability the answer is flagged as unsure
GRADE_GLOSS = [
    "No visible signs of diabetic retinopathy.",
    "A few tiny swellings of the smallest blood vessels (microaneurysms), the earliest sign.",
    "More signs than 'mild': small bleeds and fatty deposits, but not yet the 'severe' pattern.",
    "Many bleeds and vessel changes across the retina; the pattern most likely to turn proliferative.",
    "New, fragile blood vessels are growing; this is the stage that can threaten sight.",
]
assert len(GRADE_GLOSS) == len(GRADE_NAMES)

app = Flask(__name__)
_lock = threading.Lock()
_model = {}                              # filled once per server instance: {"session", "input", "size"}


class ApiError(Exception):
    """An error whose message is safe and useful to show to the visitor."""

    def __init__(self, code, message, status):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def reply(payload, status=200):
    response = jsonify(payload)
    response.status_code = status
    response.headers["Cache-Control"] = "no-store"
    return response


# ---------------------------------------------------------------------------------------------------
# Photo in
# ---------------------------------------------------------------------------------------------------
def to_square(rgb, size):
    """Make any uploaded photo look like the notebook's training photos (retina in a black square): cut away the empty
    black margin, pad to a square without stretching, then shrink or enlarge to size x size."""
    mask = rgb.max(axis=2) > 15                                    # "not black"
    if mask.mean() > 0.02:                                         # (an almost-black picture is left alone)
        rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
        rgb = rgb[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    height, width = rgb.shape[:2]
    side = max(height, width)
    canvas = np.zeros((side, side, 3), dtype=np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    canvas[top:top + height, left:left + width] = rgb
    interpolation = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return cv2.resize(canvas, (size, size), interpolation=interpolation)


def decode_photo(data):
    """Bytes of a JPG/PNG/... file -> uint8 RGB array, or an ApiError that says what to do."""
    if not data:
        raise ApiError("no_photo", "No photo was received.", 400)
    if len(data) > MAX_PHOTO_BYTES:
        raise ApiError("too_large", "That photo is too big (the limit is about 4 MB). Try a smaller copy.", 413)
    try:
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:                                              # e.g. a picture with an absurd size
        bgr = None
    if bgr is None or bgr.ndim != 3 or min(bgr.shape[:2]) < 32:
        raise ApiError("bad_photo", "I could not read that file as a picture. Please use a JPG or PNG photo.", 400)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------------
def download(url):
    """Fetch the model file into memory (https only)."""
    if not url.startswith("https://"):
        raise ApiError("model_url", f"{MODEL_URL_SETTING} must be a link that starts with https://", 503)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "trinet-dr-demo"}), timeout=60) as response:
            data = response.read()
    except Exception as error:
        raise ApiError("model_download", f"Could not download the model from {MODEL_URL_SETTING} ({type(error).__name__}). "
                       "Check that the link opens in your browser and that the repository is public.", 503) from error
    if len(data) < 1_000_000 or data[:300].lstrip().lower().startswith((b"<!doctype", b"<html")):
        raise ApiError("model_url", f"The link in {MODEL_URL_SETTING} did not give a model file (it gave {len(data)} bytes, "
                       "probably a web page). Use the direct download link of trinet_dr.onnx: on the GitHub release, "
                       "right-click the file name and choose 'Copy link address'.", 503)
    return data


def get_model():
    """Load the model once per server instance (slow the first time: it downloads ~250 MB), then reuse it."""
    with _lock:
        if not _model:
            url = os.environ.get(MODEL_URL_SETTING, "").strip()
            if not url:
                raise ApiError("no_model", f"The model is not connected yet. In Vercel open Settings > Environment Variables, "
                               f"add {MODEL_URL_SETTING} (the link to trinet_dr.onnx) and redeploy.", 503)
            data = download(url)
            try:
                session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
            except Exception as error:
                raise ApiError("bad_model", "The downloaded file is not a valid ONNX model. Re-run export_onnx.py and upload "
                               "the new file.", 503) from error
            del data
            first = session.get_inputs()[0]
            dims = first.shape[-2:]
            size = int(dims[0]) if all(isinstance(d, int) for d in dims) and dims[0] == dims[1] else IMG_SIZE
            _model.update(session=session, input=first.name, size=size)
        return _model


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def run_model(model, rgb):
    """Prepare the photo like the notebook does and return (probability of each grade, the picture the model saw)."""
    ready = preprocess_fundus(to_square(rgb, NATIVE_SIZE), model["size"])
    batch = to_model_input(ready)[None]                                 # (1, 3, size, size) float32
    logits = np.asarray(model["session"].run(None, {model["input"]: batch})[0], dtype=np.float64).reshape(-1)
    if logits.size != len(GRADE_NAMES):
        raise ApiError("bad_model", f"The model gives {logits.size} scores but {len(GRADE_NAMES)} grades were expected.", 503)
    return softmax(logits), ready


def build_answer(probs, ready, seconds):
    order = np.argsort(probs)[::-1]
    best, second = int(order[0]), int(order[1])
    done, jpeg = cv2.imencode(".jpg", cv2.cvtColor(ready, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    preview = "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode("ascii") if done else None
    return {
        "ok": True,
        "grade": best, "name": GRADE_NAMES[best], "meaning": GRADE_GLOSS[best],
        "confidence": float(probs[best]), "unsure": bool(probs[best] < UNSURE_BELOW),
        "second": {"grade": second, "name": GRADE_NAMES[second], "p": float(probs[second])},
        "probabilities": [{"grade": i, "name": name, "p": float(p)} for i, (name, p) in enumerate(zip(GRADE_NAMES, probs))],
        "preview": preview, "seconds": round(seconds, 2),
    }


# ---------------------------------------------------------------------------------------------------
# Web routes
# ---------------------------------------------------------------------------------------------------
@app.get("/")
def home():
    return send_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "public", "index.html"))


@app.get("/api/health")
def health():
    return reply({"ok": True, "model_configured": bool(os.environ.get(MODEL_URL_SETTING, "").strip()),
                  "model_loaded": bool(_model)})


@app.post("/api/predict")
def predict():
    started = time.time()
    if request.content_length and request.content_length > MAX_PHOTO_BYTES:
        raise ApiError("too_large", "That photo is too big (the limit is about 4 MB). Try a smaller copy.", 413)
    rgb = decode_photo(request.get_data(cache=False))                  # check the photo first: a bad file should not trigger a download
    probs, ready = run_model(get_model(), rgb)
    return reply(build_answer(probs, ready, time.time() - started))


@app.errorhandler(ApiError)
def api_error(error):
    return reply({"ok": False, "code": error.code, "error": error.message}, error.status)


@app.errorhandler(Exception)
def unexpected_error(error):
    if isinstance(error, HTTPException):
        return reply({"ok": False, "code": "http", "error": error.description}, error.code)
    app.logger.exception("unexpected error")
    return reply({"ok": False, "code": "server", "error": "Something went wrong on the server. Please try again."}, 500)
