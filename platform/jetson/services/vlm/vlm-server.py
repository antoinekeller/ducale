#!/usr/bin/env python3

import socket
import os
import sys
import json
import time

# ---------------------------------------------------------------------------
# Startup status, for programs that talk to this server (the vision API): while the
# model loads (~70 s) and warms up (~20 s) there is no socket yet, and a client
# should be able to say "loading, ~N s left" instead of a bare connection error.
# Written first thing, before the slow imports.  state: loading -> warming_up ->
# ready, or failed. A reader must check that `pid` is still alive.
# ---------------------------------------------------------------------------
STATUS_PATH = "/tmp/vlm-status.json"
SOCKET_PATH = "/tmp/vlm.sock"
_started = time.time()


def set_status(state, detail=None):
    tmp = STATUS_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"state": state, "pid": os.getpid(), "started": _started,
                   "since": time.time(), "detail": detail}, f)
    os.replace(tmp, STATUS_PATH)


# a socket left by a previous run would make clients connect to nothing
if os.path.exists(SOCKET_PATH):
    os.remove(SOCKET_PATH)
set_status("loading")

# FORCE OFFLINE MODE - Must be set before importing transformers
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

import msgpack
import torch
from PIL import Image
from transformers import AutoModelForCausalLM
import cv2
import numpy as np

from vlm_api import VlmApi

print("Loading model...")

start = time.time()

# Make sure to be connected to internet for the very first time to download the model from HuggingFace
# Then use model locally
try:
    model = AutoModelForCausalLM.from_pretrained(
        "vikhyatk/moondream2",
        trust_remote_code=True,
        dtype=torch.float16,
        device_map="cuda",
        local_files_only=True # look for ~/.cache/huggingface
    )
    model = torch.compile(model)
    print(f"Model loading took {time.time() - start:.02f}s")
    set_status("warming_up")
except Exception as e:
    print(f"CRITICAL ERROR: Failed to load model. Reason: {e}")
    set_status("failed", f"model load failed: {e}")
    # Cleanup the socket before exiting so the next run isn't blocked
    if os.path.exists(SOCKET_PATH):
        os.remove(SOCKET_PATH)
    sys.exit(1)

image_embeds = None
original_image = None  # keep original image for drawing


def draw_boxes(pil_image, objects, label, out_path):
    """Save a copy of pil_image with the boxes (normalised 0..1) drawn on it."""
    img_cv = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    h, w = img_cv.shape[:2]
    for box in objects:
        x1, y1 = int(box['x_min'] * w), int(box['y_min'] * h)
        x2, y2 = int(box['x_max'] * w), int(box['y_max'] * h)
        cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 255, 0), 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        ty = max(y1 - 5, th)
        cv2.rectangle(img_cv, (x1, ty - th), (x1 + tw, ty), (0, 0, 0), -1)
        cv2.putText(img_cv, label, (x1, ty - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1)
    cv2.imwrite(out_path, img_cv)


def draw_points(pil_image, points, label, out_path):
    """Save a copy of pil_image with the points (normalised 0..1) drawn on it."""
    img_cv = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    h, w = img_cv.shape[:2]
    for pt in points:
        x, y = int(pt['x'] * w), int(pt['y'] * h)
        cv2.circle(img_cv, (x, y), 5, (0, 0, 255), -1)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y - 8, th)
        cv2.rectangle(img_cv, (x, ty - th), (x + tw, ty), (0, 0, 0), -1)
        cv2.putText(img_cv, label, (x, ty - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1)
    cv2.imwrite(out_path, img_cv)

# ---------------------------------------------------------------------------
# Warm-up.
#
# The model is wrapped in torch.compile(), which compiles lazily on the first
# call *for each input shape*. That is why the first encode of a 1280x720
# frame costs ~4.7s while later ones cost ~1.8s. Running one pass per code
# path here, at the resolution the camera actually produces, moves that cost
# into startup so the first real request is already fast.
#
# The socket is bound *after* this on purpose: /tmp/vlm.sock only appears once
# the server is genuinely ready, so a client that connects early gets an
# immediate refusal instead of a mysteriously slow first call.
#
# Env overrides:
#   VLM_WARMUP=0           disable warm-up entirely
#   VLM_WARMUP_SIZE=WxH    resolution to warm (default 1280x720)
#   VLM_WARMUP_IMAGE=path  image to use (default /home/nano/drone-ai/warmup.jpg)
#   VLM_WARMUP_FULL=0      warm encode+query only, skip detect/point
# ---------------------------------------------------------------------------

WARMUP_ENABLED = os.environ.get("VLM_WARMUP", "1") != "0"
WARMUP_SIZE = os.environ.get("VLM_WARMUP_SIZE", "1280x720")
WARMUP_IMAGE = os.environ.get("VLM_WARMUP_IMAGE", "/home/nano/drone-ai/warmup.jpg")
WARMUP_FULL = os.environ.get("VLM_WARMUP_FULL", "1") != "0"


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _warmup_image():
    try:
        w, h = (int(v) for v in WARMUP_SIZE.lower().split("x"))
    except Exception:
        w, h = 1280, 720
    if os.path.exists(WARMUP_IMAGE):
        try:
            img = Image.open(WARMUP_IMAGE).convert("RGB")
            if img.size != (w, h):
                return img.resize((w, h)), f"{WARMUP_IMAGE} (resized)"
            return img, WARMUP_IMAGE
        except Exception as e:
            print(f"  warm-up image {WARMUP_IMAGE} unusable ({e}); using synthetic")
    # Structured noise rather than a flat colour, so the vision tower does
    # representative work instead of collapsing on a trivial input.
    arr = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr, "RGB"), "synthetic noise"


def warmup():
    img, src = _warmup_image()
    w, h = img.size
    print(f"Warming up ({w}x{h}, source: {src})...")
    t_all = time.time()

    embeds = None
    for i in (1, 2):
        t = time.time()
        try:
            embeds = model.encode_image(img)
            _sync()
            print(f"  encode #{i}: {time.time() - t:.02f}s")
        except Exception as e:
            print(f"  encode #{i} failed: {e}")
            return

    steps = [
        ("query", lambda: model.query(
            embeds, "What is in this image?. Answer in a single short sentence.")),
    ]
    if WARMUP_FULL:
        steps += [
            ("detect", lambda: model.detect(embeds, "object")),
            ("point", lambda: model.point(embeds, "object")),
        ]

    for name, fn in steps:
        t = time.time()
        try:
            fn()
            _sync()
            print(f"  {name}: {time.time() - t:.02f}s")
        except Exception as e:
            print(f"  {name} skipped: {e}")

    print(f"Warm-up took {time.time() - t_all:.02f}s")


if WARMUP_ENABLED:
    warmup()
else:
    print("Warm-up disabled (VLM_WARMUP=0)")

def _slot_get():
    return image_embeds, original_image


def _slot_set(embeds, image):
    global image_embeds, original_image
    image_embeds, original_image = embeds, image


# API commands (encode_image/query_image/detect_image/points_image): see vlm_api.py
api = VlmApi(model, _slot_get, _slot_set, sync=_sync,
             draw_boxes=draw_boxes, draw_points=draw_points)

server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(SOCKET_PATH)
server.listen(1)

set_status("ready")
print("✅ Server ready.")

while True:
    conn, _ = server.accept()
    data = conn.recv(10_000_000)
    request = msgpack.unpackb(data)

    cmd = request.get("cmd")

    if cmd == "encode":
        path = request["path"]
        original_image = Image.open(path)
        image_embeds = model.encode_image(original_image)
        api.invalidate()          # image ids handed out by the API are now stale
        w, h = original_image.size
        response = f"✅ Image ({w}x{h}) encoded"

    elif cmd == "query":
        if image_embeds is None:
            response = "❌ Error: No image encoded"
        else:
            question = request["question"]
            # Append a clear constraint so it finishes its thought quickly
            formatted_question = f"{question}. Answer in a single short sentence."
            result = model.query(image_embeds, formatted_question)
            response = result["answer"]

    elif cmd == "detect":
        if image_embeds is None or original_image is None:
            response = "❌ Error: No image encoded"
        else:
            question = request["question"]
            result = model.detect(image_embeds, question)
            objects = result["objects"]  # list of bounding boxes

            # Convert PIL image to OpenCV
            img_cv = cv2.cvtColor(np.array(original_image), cv2.COLOR_RGB2BGR)
            h, w = img_cv.shape[:2]

            # Draw each bounding box
            for box in objects:
                x1 = int(box['x_min'] * w)
                y1 = int(box['y_min'] * h)
                x2 = int(box['x_max'] * w)
                y2 = int(box['y_max'] * h)
                cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 255, 0), 2)  # green box

                # Draw the question text above the box
                text = question  # the same question used for detection
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                font_thickness = 1

                # Calculate text size to create a background rectangle
                (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, font_thickness)
                text_offset_x = x1
                text_offset_y = max(y1 - 5, text_height)  # 5 px above box, prevent going off top

                # Draw background rectangle for text (black with some transparency)
                cv2.rectangle(img_cv,
                              (text_offset_x, text_offset_y - text_height),
                              (text_offset_x + text_width, text_offset_y),
                              (0, 0, 0), -1)

                # Draw text in white
                cv2.putText(img_cv, text, (text_offset_x, text_offset_y - 2), font, font_scale, (255, 255, 255), font_thickness)

            # Save the image
            output_path = "/tmp/detect.png"
            cv2.imwrite(output_path, img_cv)
            response = {"objects": objects, "image": output_path}

    elif cmd == "points":
        if image_embeds is None or original_image is None:
            response = "❌ Error: No image encoded"
        else:
            question = request["question"]
            result = model.point(image_embeds, question)  # assuming your model has points() method
            points = result["points"]  # list of dicts with 'x' and 'y' normalized 0–1

            # Convert PIL image to OpenCV
            img_cv = cv2.cvtColor(np.array(original_image), cv2.COLOR_RGB2BGR)
            h, w = img_cv.shape[:2]

            for pt in points:
                x = int(pt['x'] * w)
                y = int(pt['y'] * h)

                # Draw a small circle for the point
                cv2.circle(img_cv, (x, y), radius=5, color=(0, 0, 255), thickness=-1)  # red dot

                # Draw the question text near the point
                text = question
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                font_thickness = 1

                (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, font_thickness)
                text_offset_x = x
                text_offset_y = max(y - 5, text_height)  # slightly above point

                # Draw background rectangle for text
                cv2.rectangle(img_cv,
                              (text_offset_x, text_offset_y - text_height),
                              (text_offset_x + text_width, text_offset_y),
                              (0, 0, 0), -1)

                # Draw text in white
                cv2.putText(img_cv, text, (text_offset_x, text_offset_y - 2), font, font_scale, (255, 255, 255), font_thickness)

            # Save the image
            output_path = "/tmp/points.png"
            cv2.imwrite(output_path, img_cv)
            response = {"points": points, "image": output_path}

    elif cmd in VlmApi.COMMANDS:
        response = api.handle(request)

    else:
        response = "❌ Error: Unknown command"

    conn.send(msgpack.packb(response))
    conn.close()
