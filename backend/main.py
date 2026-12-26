# BACKEND: FastAPI server for image, video, webcam and enrolment.
# Run from the project folder:  uvicorn backend.main:app
import json, tempfile, threading, time
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

from model import detector, load_model, to_tensor

ROOT = Path(__file__).resolve().parent.parent
GALLERY_FILE = ROOT / "gallery.json"

# Loaded ONCE, when the server starts
model = load_model(ROOT / "face_model.pth")
config = json.loads((ROOT / "config.json").read_text())
gallery = json.loads(GALLERY_FILE.read_text()) if GALLERY_FILE.exists() else {}   # name -> embeddings
lock = threading.Lock()   # one request uses the detector and model at a time
app = FastAPI()


def detect(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))


def embed(img, box):
    x, y, w, h = box
    with torch.no_grad():
        return model(to_tensor(img[y:y+h, x:x+w]).unsqueeze(0))[0].numpy()


def identify(vector):
    best_name, best_dist = "Unknown", None
    for name, vectors in gallery.items():
        dist = float(np.linalg.norm(np.array(vectors) - vector, axis=1).min())   # nearest neighbour
        if best_dist is None or dist < best_dist:
            best_name, best_dist = name, dist
    if best_dist is None or best_dist >= config["threshold"]:
        best_name = "Unknown"
    return best_name, best_dist


def recognize(img):
    with lock:
        faces = []
        for box in detect(img):
            name, dist = identify(embed(img, box))
            faces.append({"box": [int(v) for v in box], "name": name,
                          "distance": None if dist is None else round(dist, 3)})
        return faces


def smooth(old, new):
    # average each box with the previous box of the same person, to reduce jumping
    for face in new:
        for prev in old:
            close = abs(face["box"][0] - prev["box"][0]) < 50 and abs(face["box"][1] - prev["box"][1]) < 50
            if close and face["name"] == prev["name"]:
                face["box"] = [(a + b) // 2 for a, b in zip(face["box"], prev["box"])]
                break
    return new

def stabilise(old, new):
    # webcam: show a name only if it appears in 4 of the last 5 results
    for face in new:
        x, y = face["box"][:2]
        prev = next((p for p in old if abs(p["box"][0] - x) < 60 and abs(p["box"][1] - y) < 60), None)
        face["votes"] = (prev["votes"] if prev else [])[-4:] + [face["name"]]
        name = max(set(face["votes"]), key=face["votes"].count)
        face["name"] = name if face["votes"].count(name) >= 4 else "Unknown"
    return new

def hold_names(old, new, keep=25):
    # video: follow a moving face and keep its recognised name for a short time
    for face in new:
        x, y, w, h = face["box"]
        prev = next((p for p in old
                     if abs(p["box"][0] - x) < w and abs(p["box"][1] - y) < h), None)
        face["missed"] = 0
        if face["name"] == "Unknown" and prev and prev["name"] != "Unknown" and prev["missed"] < keep:
            face["name"], face["missed"] = prev["name"], prev["missed"] + 1
    return new

def read_image(data):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "This file is not a valid image.")
    return img


@app.post("/recognize")
def recognize_image(file: UploadFile = File(...)):
    img = read_image(file.file.read())
    start = time.time()
    faces = recognize(img)
    return {"faces": faces, "latency_ms": round((time.time() - start) * 1000)}


@app.post("/video")
def recognize_video(file: UploadFile = File(...), skip: int = Form(3)):
    skip = max(2, min(skip, 4))   # run the model on every 2nd to 4th frame
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "video.mp4")
        Path(path).write_bytes(file.file.read())
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        frames, faces, count, start = [], [], 0, time.time()
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if count % skip == 0:
                faces = hold_names(faces, smooth(faces, recognize(img)))
            frames.append({"time": count / fps, "faces": faces})   # skipped frames reuse the last result
            count += 1
        cap.release()
    if count == 0:
        raise HTTPException(400, "Could not read this video.")
    return {"frames": frames, "processing_fps": round(count / (time.time() - start), 1)}


@app.websocket("/ws")
async def webcam(ws: WebSocket, skip: int = 3):
    await ws.accept()
    skip = max(2, min(skip, 4))
    faces, count, latency = [], 0, 0
    try:
        while True:
            data = await ws.receive_bytes()   # one JPEG frame from the browser
            if count % skip == 0:
                start = time.time()
                img = read_image(data)
                faces = hold_names(faces, stabilise(faces, await run_in_threadpool(recognize, img)), keep=8)
                latency = round((time.time() - start) * 1000)
            count += 1
            await ws.send_json({"faces": faces, "latency_ms": latency})
    except WebSocketDisconnect:
        pass


@app.post("/enroll")
def enroll(name: str = Form(...), files: list[UploadFile] = File(...)):
    name = name.strip()
    if not name or name == "Unknown":
        raise HTTPException(400, "Please enter a valid name.")
    vectors = []
    for f in files:
        img = read_image(f.file.read())
        with lock:
            boxes = detect(img)
            if len(boxes) == 1:   # only photos with exactly one face are used
                vectors.append(embed(img, boxes[0]).tolist())
    if not vectors:
        raise HTTPException(400, "No usable photo. Each photo needs exactly one clear face.")
    gallery.setdefault(name, []).extend(vectors)
    GALLERY_FILE.write_text(json.dumps(gallery))
    return {"name": name, "added": len(vectors)}


@app.get("/gallery")
def show_gallery():
    return {name: len(vectors) for name, vectors in gallery.items()}


# DELETE: remove one person from the gallery
@app.delete("/gallery/{name}")
def delete_person(name: str):
    if name not in gallery:
        raise HTTPException(404, "Person not found.")
    del gallery[name]
    GALLERY_FILE.write_text(json.dumps(gallery))
    return {"deleted": name}
    
# Serves the web page (keep this last)
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True, check_dir=False), name="frontend")
