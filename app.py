# Nyxion Labs — Invoice Extraction (Gradio, EasyOCR + lenient total finder)
# Upload a single invoice/receipt image → get detected "Total" and supporting line.

import re
import numpy as np
import gradio as gr
import cv2

# Try to import EasyOCR
try:
    import easyocr

    EASYOCR_AVAILABLE = True
    print("[Invoice] EasyOCR loaded successfully")
except ImportError as e:
    EASYOCR_AVAILABLE = False
    print(f"[Invoice] EasyOCR import failed: {e}")
    print("[Invoice] Make sure requirements.txt includes: easyocr, torch, torchvision")

# Global reader instance (lazy loaded)
_READER = None

# Currency/amount detector (lenient)
AMOUNT_RX = r"(?<!\w)(?:USD|RM|S\$|\$|£|€)?\s*([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{1,2})|[0-9]+(?:\.[0-9]{1,2}))\b"


def get_reader(languages=("en",)):
    """Lazy load EasyOCR reader"""
    global _READER
    if not EASYOCR_AVAILABLE:
        return None
    if _READER is None:
        print(f"[Invoice] Initializing EasyOCR reader with languages: {languages}")
        _READER = easyocr.Reader(list(languages), gpu=False)
        print("[Invoice] Reader initialized")
    return _READER


def preprocess_for_ocr(img: np.ndarray) -> np.ndarray:
    """Robust normalization to stabilize OCR on varied receipts"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    gray = cv2.fastNlMeansDenoising(gray, h=12)
    gray = cv2.convertScaleAbs(gray, alpha=1.15, beta=8)
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 35, 15)
    return th


def easyocr_lines(img: np.ndarray, lang=("en",)):
    """Extract text lines using EasyOCR"""
    reader = get_reader(lang)
    if reader is None:
        raise ValueError("EasyOCR not available")

    # returns [ [bbox, text, conf], ... ] in rough reading order
    res = reader.readtext(img, detail=1, paragraph=False, decoder="greedy")
    lines = [text.strip() for _, text, conf in res if text and text.strip()]
    return lines[:500]


def pick_total(lines):
    """Find the most likely total amount from OCR lines"""
    # Soft scoring around presence of "total" terms and numeric size
    scored = []
    for y, s in enumerate(lines):
        low = s.lower()
        label = 0.0
        if any(w in low for w in ["grand total", "total", "amount due", "balance due", "amount payable"]):
            label += 2.2
        if any(w in low for w in ["subtotal", "sub total", "change", "cash", "tendered", "tax", "gst", "vat", "sst"]):
            label -= 0.9

        for m in re.finditer(AMOUNT_RX, s, flags=re.IGNORECASE):
            raw = m.group(0).strip()
            try:
                val = float(m.group(1).replace(",", ""))
            except:
                continue
            score = 1.6 * label + 0.28 * y + 0.25 * np.log1p(val)
            scored.append((score, raw, val, s))

    if scored:
        scored.sort(key=lambda t: t[0], reverse=True)
        best = scored[0]
        return {"total": best[1], "numeric_total": best[2], "evidence_line": best[3]}

    # Fallback: biggest number in all lines
    glob = []
    for s in lines:
        for m in re.finditer(AMOUNT_RX, s, flags=re.IGNORECASE):
            try:
                glob.append((float(m.group(1).replace(",", "")), m.group(0).strip(), s))
            except:
                pass
    if glob:
        glob.sort(key=lambda t: t[0], reverse=True)
        v, raw, src = glob[0]
        return {"total": raw, "numeric_total": v, "evidence_line": src}

    return {"total": None, "numeric_total": None, "evidence_line": None}


def extract_invoice(img: np.ndarray, languages: str = "en"):
    """Main extraction function"""
    if img is None:
        return {"error": "Please upload an invoice/receipt image."}, ""

    if not EASYOCR_AVAILABLE:
        return {
            "error": "EasyOCR not available",
            "message": "Make sure requirements.txt includes: easyocr, torch, torchvision",
            "status": "Check Space logs for details"
        }, ""

    try:
        prep = preprocess_for_ocr(img)
        langs = tuple([x.strip() for x in languages.split(",") if x.strip()]) or ("en",)

        print(f"[Invoice] Running OCR with languages: {langs}")
        lines = easyocr_lines(prep, lang=langs)

        result = pick_total(lines)
        result["line_count"] = len(lines)
        result["status"] = "success"

        return result, "\n".join(lines[:40])

    except Exception as e:
        print(f"[Invoice] Error during extraction: {e}")
        return {"error": str(e), "status": "failed"}, ""


# UI
with gr.Blocks(theme=gr.themes.Soft(), title="Nyxion Labs Invoice Extraction") as demo:
    gr.Markdown("""
    # Nyxion Labs · Invoice Extraction

    Upload an invoice or receipt image to automatically extract the total amount.
    Uses EasyOCR for text recognition.
    """)

    if not EASYOCR_AVAILABLE:
        gr.Markdown("""
        ⚠️ **EasyOCR Not Available**

        The required dependencies are not installed. Make sure your `requirements.txt` includes:
        ```
        easyocr
        torch
        torchvision
        ```

        Then restart the Space.
        """)

    with gr.Row():
        img_in = gr.Image(type="numpy", label="Upload invoice/receipt")
        langs = gr.Textbox(value="en", label="OCR languages (comma-separated)",
                           placeholder="e.g., en,fr,es")

    run_btn = gr.Button("Extract Total", variant="primary", size="lg")

    with gr.Row():
        out_json = gr.JSON(label="Detected total + evidence")
    with gr.Row():
        out_text = gr.Textbox(label="OCR lines (first 40)", lines=12)

    run_btn.click(extract_invoice, inputs=[img_in, langs], outputs=[out_json, out_text])

    # Show status on load
    demo.load(
        lambda: {
            "easyocr_available": EASYOCR_AVAILABLE,
            "status": "ready" if EASYOCR_AVAILABLE else "missing_dependencies"
        },
        outputs=out_json
    )

if __name__ == "__main__":
    demo.launch()