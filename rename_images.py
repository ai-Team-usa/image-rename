import os
import re
import io
import json
import base64
import urllib.request

# ===== Settings =====
TARGET_DIR = "."  # Path to the folder containing images (keep "." for current folder)
DRY_RUN = True    # Keep True initially for a test run
MODEL = "qwen3.5:0.8b"
# ====================

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

def encode_image_resized(filepath, max_size=512):
    if HAS_PIL:
        with Image.open(filepath) as img:
            img = img.convert("RGB")
            img.thumbnail((max_size, max_size))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=80)
            return base64.b64encode(buf.getvalue()).decode("utf-8")
    else:
        with open(filepath, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
files = sorted([
    f for f in os.listdir(TARGET_DIR)
    if f.lower().endswith(EXTENSIONS) and os.path.isfile(os.path.join(TARGET_DIR, f))
])

print(f"Target images: {len(files)} (Image resizing: {'Enabled' if HAS_PIL else 'Disabled'})\n")

for idx, filename in enumerate(files, start=1):
    filepath = os.path.join(TARGET_DIR, filename)
    print(f"[{idx}/{len(files)}] Analyzing {filename}...", end=" ", flush=True)

    img_b64 = encode_image_resized(filepath)

    payload = {
        "model": MODEL,
        "prompt": "Describe this image in 3 to 5 English words using lowercase kebab-case (e.g., dog-running-in-park). Output ONLY the words, no symbols or extension.",
        "images": [img_b64],
        "stream": False,
        "think": False,
        "options": {
            "num_predict": 25,
            "temperature": 0.2
        }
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

    clean_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip().lower()
    clean_text = re.sub(r"[^a-z0-9\-]", "-", clean_text)
    clean_text = re.sub(r"-+", "-", clean_text).strip("-")

    if not clean_text:
        clean_text = "image"

    ext = os.path.splitext(filename)[1].lower()
    new_name = f"{idx:03d}_{clean_text[:40]}{ext}"
    print(f"-> {new_name}")

    if not DRY_RUN:
        os.rename(filepath, os.path.join(TARGET_DIR, new_name))

print("\nDone.")
