"""Preprocessing and OCR inference, carried over from Machine Project 1.
Only worker nodes import this; the master never runs Tesseract."""
import io
import os

import pytesseract
from PIL import Image, ImageOps

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Tesseract installation path on Windows (falls back to whatever is on PATH)
WINDOWS_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(WINDOWS_TESSERACT):
    pytesseract.pytesseract.tesseract_cmd = WINDOWS_TESSERACT

# Bundled model so every worker node uses the same one
TESSDATA_DIR = os.path.join(BASE_DIR, "tessdata")
if os.path.isdir(TESSDATA_DIR):
    os.environ["TESSDATA_PREFIX"] = TESSDATA_DIR

# One CPU thread per Tesseract call. Otherwise Tesseract's internal OpenMP
# threads compete with our worker processes and distort the speedup numbers.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

OCR_CONFIG = "--oem 1 --psm 3 -l eng"


def check_tesseract():
    try:
        pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError:
        raise SystemExit("Tesseract is not installed or not on PATH. Install it, then run this again.")


def decode_image(data):
    """Turn the raw file bytes received from the master into a PIL image."""
    with Image.open(io.BytesIO(data)) as img:
        return img.convert("RGB")  # forces the full decode


def preprocess_image(image):
    image = ImageOps.grayscale(image)
    image = ImageOps.autocontrast(image)
    return image


def run_ocr(image):
    return pytesseract.image_to_string(image, config=OCR_CONFIG).strip()
