"""The web page. Run it from this folder with: uvicorn main:app"""
import base64
import inspect
import io
import json
import os
import threading
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from PIL import Image

import models
import pipeline

MAX_BYTES = 30 * 1024 * 1024  # the page sends the original file
MAX_PIXELS = 50_000_000
HERE = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
one_at_a_time = threading.Lock()  # the models use every core, so stages take turns


@app.middleware("http")
async def limit_upload(request: Request, call_next):
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if not size.isdigit() or int(size) > MAX_BYTES:
            return JSONResponse({"detail": "That photo is over 30 MB."}, status_code=413)
    return await call_next(request)


def read_photo(photo):
    data = photo.file.read()
    try:
        with Image.open(io.BytesIO(data)) as header:  # only reads the size, not the pixels
            too_big = header.width * header.height > MAX_PIXELS
    except Exception:
        raise HTTPException(400, "That file isn't a photo we can read.")
    if too_big:
        raise HTTPException(413, "That photo has too many pixels.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "That file isn't a photo we can read.")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_corners(text):
    try:
        corners = np.array(json.loads(text), dtype=np.float32)
    except (ValueError, TypeError):
        raise HTTPException(400, "The corners are not valid.")
    if corners.shape != (4, 2) or not np.isfinite(corners).all() or np.abs(corners).max() > 20000:
        raise HTTPException(400, "The corners are not valid.")
    if not pipeline.good_corners(corners):
        raise HTTPException(400, "The corners cross each other or are too close. Drag them apart.")
    return corners


def size_of(model):
    return f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters"


# What the page shows next to each picture: what ran, and its real source code
STAGES = {
    "flattened": ("OpenCV edges, corners and homography, no model", [pipeline.flatten_photo, pipeline.flatten, pipeline.detect]),
    "mask": (f"Fine-tuned Attention U-Net, {size_of(pipeline.mask_model)}", [pipeline.find_scratches, pipeline.predict_mask, models.AttentionGate]),
    "restored": (f"Big LaMa, {size_of(pipeline.lama)}", [pipeline.restore, pipeline.fill]),
    "colorized": (f"Fine-tuned ECCV16, {size_of(pipeline.color_model)}", [pipeline.colorize]),
    "sharpened": (f"SimpleSRCNN, {size_of(pipeline.sharp_model)}", [pipeline.sharpen, models.SimpleSRCNN]),
}


def show_call(function, args):
    """The call that just ran, with what each parameter was."""
    names = list(inspect.signature(function).parameters)
    lines = [f"{function.__name__}({', '.join(names)})"]
    for name, value in zip(names, args):
        if value.size > 8:
            what = "mask" if value.ndim == 2 else "photo"
            lines.append(f"# {name}: {what}, {value.shape[1]} x {value.shape[0]} pixels")
        else:
            lines.append(f"# {name}: {value.round().astype(int).tolist()}")
    return "\n".join(lines)


def message(name, img, seconds, call):
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    _, png = cv2.imencode(".png", img)
    ran, functions = STAGES[name]
    return json.dumps({
        "stage": name,
        "image": base64.b64encode(png).decode(),
        "ran": ran,
        "seconds": round(seconds, 1),
        "call": call,
        "code": [inspect.getsource(f).strip() for f in functions],
    }) + "\n"


@app.get("/")
def page():
    return FileResponse(f"{HERE}/index.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/corners")
def corners(photo: UploadFile = File()):
    img = read_photo(photo)
    with one_at_a_time:
        found = pipeline.find_corners(img)
    return {"corners": None if found is None else found.tolist()}


def run(stage, *args):
    with one_at_a_time:
        start = time.time()
        return stage(*args), time.time() - start, show_call(stage, args)


def first_stages(img, points, sharpen):
    flat, *info = run(pipeline.flatten_photo, img, points)
    yield message("flattened", flat, *info)
    mask, *info = run(pipeline.find_scratches, flat)
    yield message("mask", mask, *info)
    yield from last_stages(flat, mask, sharpen)


def last_stages(flat, mask, sharpen):
    result, *info = run(pipeline.restore, flat, mask)
    yield message("restored", result, *info)
    result, *info = run(pipeline.colorize, result)
    yield message("colorized", result, *info)
    if sharpen:
        result, *info = run(pipeline.sharpen, result)
        yield message("sharpened", result, *info)
    yield json.dumps({"done": True}) + "\n"


def send(stages):  # each stage is sent to the page as soon as it's done
    def lines():
        try:
            yield from stages
        except Exception as error:
            print("stage failed:", repr(error), flush=True)
            yield json.dumps({"error": "Something went wrong on this photo. Try another one."}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"})


@app.post("/restore")
def restore(photo: UploadFile = File(), corners: str = Form(), sharpen: bool = Form(False)):
    return send(first_stages(read_photo(photo), read_corners(corners), sharpen))


@app.post("/refill")
def refill(photo: UploadFile = File(), mask: UploadFile = File(), dx: int = Form(), dy: int = Form(), sharpen: bool = Form(False)):
    """Fill again after the mask was moved on the page. photo is the flattened one."""
    flat, white = read_photo(photo), read_photo(mask)[:, :, 0]
    h, w = flat.shape[:2]
    if white.shape != (h, w) or max(h, w) > pipeline.MAX_SIDE or abs(dx) > w or abs(dy) > h:
        raise HTTPException(400, "The mask doesn't fit the photo.")
    white = (white > 127).astype(np.uint8) * 255
    return send(last_stages(flat, pipeline.move_mask(white, dx, dy), sharpen))
