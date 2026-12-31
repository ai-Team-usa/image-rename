import os
import re
import io
import json
import pickle
import base64
import warnings
import urllib.request
import numpy as np
import cv2
from PIL import Image
from insightface.app import FaceAnalysis

# Suppress harmless FutureWarning from scikit-image inside InsightFace
warnings.filterwarnings("ignore", category=FutureWarning)

# ===== CONFIGURATION =====
TARGET_DIR = "."                         # Folder containing images to rename
KNOWN_DIR = r"C:\Users\<Your Profile>\Pictures\known_faces" # Fixed folder containing reference face photos
CACHE_FILE = os.path.join(KNOWN_DIR, "faces_cache.pkl")
DRY_RUN = True                           # Set to False to apply actual renaming
MODEL = "qwen3.5:4b"
SIMILARITY_THRESHOLD = 0.45              # Face match threshold (0.40 - 0.50 recommended)
# =========================

# 1. Initialize InsightFace (CPU mode)
print("Loading face recognition model...")
app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

def load_image_cv2(filepath):
    data = np.fromfile(filepath, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

# 2. Load from cache if available, otherwise extract from images
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "rb") as f:
        known_faces = pickle.load(f)
    print(f"Loaded {len(known_faces)} registered faces from cache.\n")
else:
    known_faces = []
    if os.path.exists(KNOWN_DIR):
        for fname in os.listdir(KNOWN_DIR):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                person_name = os.path.splitext(fname)[0].split("_")[0].lower()
                img = load_image_cv2(os.path.join(KNOWN_DIR, fname))
                if img is not None:
                    faces = app.get(img)
                    if faces:
                        largest_face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
                        known_faces.append((person_name, largest_face.normed_embedding))
                        print(f"Registered face: {person_name} ({fname})")
        if known_faces:
            with open(CACHE_FILE, "wb") as f:
                pickle.dump(known_faces, f)
    else:
        print(f"Warning: Reference folder not found at {KNOWN_DIR}")
    print(f"\nTotal registered faces: {len(known_faces)}\n")

def identify_people(filepath):
    if not known_faces:
        return []
    img = load_image_cv2(filepath)
    if img is None:
        return []
    faces = app.get(img)
    found_names = []
    for face in faces:
        best_score = -1.0
        best_name = None
        for name, ref_emb in known_faces:
            score = float(np.dot(face.normed_embedding, ref_emb))
            if score > best_score:
                best_score = score
                best_name = name
        if best_score >= SIMILARITY_THRESHOLD and best_name not in found_names:
            found_names.append(best_name)
    return found_names

def encode_image_resized(filepath, max_size=512):
    with Image.open(filepath) as img:
        img = img.convert("RGB")
        img.thumbnail((max_size, max_size))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

# 3. Process target images
EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
files = sorted([
    f for f in os.listdir(TARGET_DIR)
    if f.lower().endswith(EXTENSIONS) and os.path.isfile(os.path.join(TARGET_DIR, f))
])

print(f"Target images found: {len(files)}\n")

for idx, filename in enumerate(files, start=1):
    filepath = os.path.join(TARGET_DIR, filename)
    print(f"[{idx}/{len(files)}] Processing {filename}...", end=" ", flush=True)

    # Identify known people in the image
    people = identify_people(filepath)

    # Generate scene/action description via Ollama (Qwen3.5:4b)
    img_b64 = encode_image_resized(filepath)
    payload = {
        "model": MODEL,
        "prompt": "Describe the action or background of this image in 3 to 4 English words using lowercase kebab-case (e.g., eating-cake-at-cafe). Avoid using 'man' or 'woman' if possible. Output ONLY the words.",
        "images": [img_b64],
        "stream": False,
        "think": False,
        "options": {"num_predict": 25, "temperature": 0.2}
    }

    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as res:
            data = json.loads(res.read().decode("utf-8"))
            raw_text = data.get("response", "")
    except Exception as e:
        print(f"Error: {e}")
        continue

    clean_desc = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip().lower()
    clean_desc = re.sub(r"[^a-z0-9\-]", "-", clean_desc)
    clean_desc = re.sub(r"-+", "-", clean_desc).strip("-") or "image"

    # Combine identified names and scene description
    if people:
        prefix_people = "-".join(people)
        combined = f"{prefix_people}-{clean_desc}"
    else:
        combined = clean_desc

    ext = os.path.splitext(filename)[1].lower()
    new_name = f"{idx:03d}_{combined[:45]}{ext}"
    print(f"-> {new_name}")

    if not DRY_RUN:
        os.rename(filepath, os.path.join(TARGET_DIR, new_name))

print("\nDone.")
