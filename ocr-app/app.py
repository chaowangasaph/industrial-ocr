import os
import re
import time
import json
import uuid
import logging
import traceback
from logging.handlers import RotatingFileHandler
from datetime import datetime
import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image
import io
import requests

app = Flask(__name__)
CORS(app)
app.json.sort_keys = False

UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "bmp", "webp"}
MAX_FILE_SIZE = 10 * 1024 * 1024
LOG_FOLDER = "logs"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

os.makedirs(LOG_FOLDER, exist_ok=True)


def setup_logging():
    log_format = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    access_logger = logging.getLogger("access_log")
    access_logger.setLevel(logging.INFO)
    access_logger.propagate = False
    if not access_logger.handlers:
        access_handler = RotatingFileHandler(
            os.path.join(LOG_FOLDER, "access.log"),
            maxBytes=10 * 1024 * 1024,
            backupCount=10,
            encoding="utf-8",
        )
        access_handler.setFormatter(log_format)
        access_handler.setLevel(logging.INFO)
        access_logger.addHandler(access_handler)

    result_logger = logging.getLogger("result_log")
    result_logger.setLevel(logging.INFO)
    result_logger.propagate = False
    if not result_logger.handlers:
        result_handler = RotatingFileHandler(
            os.path.join(LOG_FOLDER, "result.log"),
            maxBytes=10 * 1024 * 1024,
            backupCount=10,
            encoding="utf-8",
        )
        result_handler.setFormatter(log_format)
        result_handler.setLevel(logging.INFO)
        result_logger.addHandler(result_handler)

    error_logger = logging.getLogger("error_log")
    error_logger.setLevel(logging.ERROR)
    error_logger.propagate = False
    if not error_logger.handlers:
        error_handler = RotatingFileHandler(
            os.path.join(LOG_FOLDER, "error.log"),
            maxBytes=10 * 1024 * 1024,
            backupCount=10,
            encoding="utf-8",
        )
        error_handler.setFormatter(log_format)
        error_handler.setLevel(logging.ERROR)
        error_logger.addHandler(error_handler)

    return access_logger, result_logger, error_logger


access_logger, result_logger, error_logger = setup_logging()


def get_client_ip():
    return request.headers.get("X-Forwarded-For", request.remote_addr or "unknown")


def safe_json_dumps(obj):
    try:
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return str(obj)


def get_req_id():
    return getattr(request, "req_id", "-")


@app.before_request
def log_request_start():
    request.start_time = time.time()
    if request.path.startswith("/api/"):
        request.req_id = uuid.uuid4().hex[:12]
        access_logger.info(
            "REQ | req_id=%s | ip=%s | method=%s | path=%s | args=%s",
            get_req_id(),
            get_client_ip(),
            request.method,
            request.path,
            safe_json_dumps(request.args),
        )


@app.after_request
def log_response(response):
    if request.path.startswith("/api/"):
        duration_ms = (time.time() - request.start_time) * 1000 if hasattr(request, "start_time") else -1
        access_logger.info(
            "RES | req_id=%s | ip=%s | method=%s | path=%s | status=%d | duration_ms=%.2f",
            get_req_id(),
            get_client_ip(),
            request.method,
            request.path,
            response.status_code,
            duration_ms,
        )
        try:
            if response.content_type and "application/json" in response.content_type:
                resp_body = response.get_data(as_text=True)
                parsed = json.loads(resp_body)
                result_logger.info(
                    "RESULT | req_id=%s | ip=%s | path=%s | status=%d | body=%s",
                    get_req_id(),
                    get_client_ip(),
                    request.path,
                    response.status_code,
                    safe_json_dumps(parsed),
                )
        except Exception:
            pass
    return response

# Force PaddleOCR models to use paddle_dynamic engine (avoids PIR + OneDNN crash)
import paddlex.inference.models as _px_models
_resolve_default = _px_models._resolve_default_paddle_engine
def _force_dynamic(model_name):
    supported = _px_models._get_supported_engines(model_name)
    for engine in ("paddle_dynamic", "paddle_static"):
        if engine in supported:
            return engine
    return _resolve_default(model_name)
_px_models._resolve_default_paddle_engine = _force_dynamic

from paddleocr import PaddleOCR
ocr_engine = PaddleOCR(
    use_textline_orientation=True,
    lang='ch',
    text_det_limit_side_len=960,
    text_det_limit_type='min',
    text_det_box_thresh=0.15,
    text_det_thresh=0.1,
)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def compress_image(image_bytes, max_size=(1600, 1600), quality=90):
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    img.thumbnail(max_size, Image.LANCZOS)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def infer_parameter_type(text):
    text = text.strip()
    if re.search(r'[°℃℉]', text) or re.search(r'\d+\s*°\s*[CFcf]', text):
        return "temperature"
    if re.search(r'\d+\s*[µum]?[Vv]\b', text) or re.search(r'\d+V$', text):
        return "voltage"
    if re.search(r'^[A-Z0-9]{2,}[-][A-Z0-9-]+$', text) or re.search(r'^(SN|S/N|NO|NO\.|#)\s*:?\s*[A-Z0-9-]+$', text, re.IGNORECASE):
        return "serial_number"
    if re.search(r'\d+\.?\d*\s*(mm|cm|m|kg|g|psi|bar|Pa|%|rpm|Hz|kHz|MHz)', text, re.IGNORECASE):
        return "equipment_label"
    return "unknown"


def extract_unit(text):
    text = text.strip()
    m = re.search(r'[°℃℉]\s*[CFcf]?', text)
    if m:
        return m.group(0)
    m = re.search(r'(\d+(?:\.\d+)?)\s*(mm|cm|m|km|kg|g|mg|psi|bar|Pa|kPa|MPa|%|ppm|rpm|L|ml|µF|nF|pF|V|A|W|Hz|kHz|MHz|Ω|kΩ|MΩ)', text)
    if m:
        return m.group(2)
    m = re.search(r'\b([kKmMgGtT]?[WVAΩHz])\b', text)
    if m and m.group(1) not in ('A',):
        return m.group(1)
    return "none"


def paddle_ocr_parse(image_bytes, confidence_threshold=0.3, req_id="-"):
    start = time.time()
    try:
        img_data = compress_image(image_bytes)
        img = Image.open(io.BytesIO(img_data))
        img_array = np.array(img)
        orig_size = len(image_bytes)
        comp_size = len(img_data)

        results = ocr_engine.ocr(img_array)

        combined_texts = []
        combined_scores = []
        if results:
            page = results[0]
            texts = page.get("rec_texts", [])
            scores = page.get("rec_scores", [])
            for text, score in zip(texts, scores):
                if score < confidence_threshold:
                    continue
                t = str(text).strip()
                if t:
                    combined_texts.append(t)
                    combined_scores.append(score)

        if not combined_texts:
            result = {
                "status": "error",
                "device_count": 0,
                "extracted_data": [],
                "error_message": "No recognizable equipment or alphanumeric displays found in the image."
            }
            result_logger.info(
                "OCR | req_id=%s | no_text | source_bytes=%d | comp_bytes=%d | elapsed_ms=%.2f",
                req_id, orig_size, comp_size, (time.time() - start) * 1000,
            )
            return result

        full_text = "".join(combined_texts)
        avg_score = sum(combined_scores) / len(combined_scores)
        result = {
            "status": "success",
            "device_count": 1,
            "extracted_data": [{
                "display_value": full_text,
                "device_index": 1,
                "parameter_type": infer_parameter_type(full_text),
                "unit": extract_unit(full_text),
                "confident": avg_score >= 0.8
            }]
        }
        result_logger.info(
            "OCR | req_id=%s | success | text=%s | type=%s | unit=%s | avg_score=%.3f | confident=%s | raw_items=%s | elapsed_ms=%.2f",
            req_id,
            full_text,
            result["extracted_data"][0]["parameter_type"],
            result["extracted_data"][0]["unit"],
            avg_score,
            result["extracted_data"][0]["confident"],
            safe_json_dumps(combined_texts),
            (time.time() - start) * 1000,
        )
        return result
    except Exception as e:
        error_logger.error("OCR | req_id=%s | exception | error=%s\n%s", req_id, str(e), traceback.format_exc())
        return {
            "status": "error",
            "device_count": 0,
            "extracted_data": [],
            "error_message": f"OCR processing error: {str(e)}"
        }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/ocr", methods=["GET", "POST"])
def ocr_endpoint():
    req_id = get_req_id()
    if request.method == "POST":
        if "image" not in request.files:
            result = {
                "status": "error",
                "device_count": 0,
                "extracted_data": [],
                "error_message": "No image file provided in 'image' field."
            }
            result_logger.info("REQ | req_id=%s | source=post | error=no_image_field", req_id)
            return jsonify(result), 400
        file = request.files["image"]
        ext = file.filename.rsplit(".", 1)[1].lower() if "." in file.filename else ""
        if ext not in ALLOWED_EXTENSIONS:
            result = {
                "status": "error",
                "device_count": 0,
                "extracted_data": [],
                "error_message": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            }
            result_logger.info("REQ | req_id=%s | source=post | filename=%s | error=unsupported_type", req_id, file.filename)
            return jsonify(result), 415
        image_bytes = file.read()
        result_logger.info("REQ | req_id=%s | source=post | filename=%s | size=%d", req_id, file.filename, len(image_bytes))
        result = paddle_ocr_parse(image_bytes, req_id=req_id)
        return jsonify(result), 200

    url = request.args.get("url", "")
    path = request.args.get("path", "")

    if url:
        try:
            result_logger.info("REQ | req_id=%s | source=url | url=%s", req_id, url)
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            image_bytes = resp.content
            result = paddle_ocr_parse(image_bytes, req_id=req_id)
            return jsonify(result), 200
        except requests.exceptions.RequestException as e:
            error_logger.error("DOWNLOAD | req_id=%s | url=%s | error=%s", req_id, url, str(e))
            result = {
                "status": "error",
                "device_count": 0,
                "extracted_data": [],
                "error_message": f"Failed to download image: {str(e)}"
            }
            result_logger.info("REQ | req_id=%s | source=url | error=download_failed | detail=%s", req_id, str(e))
            return jsonify(result), 400
        except Exception as e:
            error_logger.error("DOWNLOAD | req_id=%s | url=%s | exception=%s\n%s", req_id, url, str(e), traceback.format_exc())
            result = {
                "status": "error",
                "device_count": 0,
                "extracted_data": [],
                "error_message": str(e)
            }
            result_logger.info("REQ | req_id=%s | source=url | error=exception | detail=%s", req_id, str(e))
            return jsonify(result), 500
        finally:
            import gc
            gc.collect()

    if path:
        result_logger.info("REQ | req_id=%s | source=path | path=%s", req_id, path)
        if not os.path.exists(path):
            result = {
                "status": "error",
                "device_count": 0,
                "extracted_data": [],
                "error_message": f"Image file not found: {path}"
            }
            result_logger.info("REQ | req_id=%s | source=path | error=not_found", req_id)
            return jsonify(result), 404
        ext = os.path.splitext(path)[1].lstrip(".").lower()
        if ext not in ALLOWED_EXTENSIONS:
            result = {
                "status": "error",
                "device_count": 0,
                "extracted_data": [],
                "error_message": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            }
            result_logger.info("REQ | req_id=%s | source=path | error=unsupported_type", req_id)
            return jsonify(result), 415
        with open(path, "rb") as f:
            image_bytes = f.read()
        result = paddle_ocr_parse(image_bytes, req_id=req_id)
        return jsonify(result), 200

    result = {
        "status": "error",
        "device_count": 0,
        "extracted_data": [],
        "error_message": "Please provide a 'url' (web address) or 'path' (local path) parameter."
    }
    result_logger.info("REQ | req_id=%s | source=get | error=missing_param", req_id)
    return jsonify(result), 400


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "OCR API", "model": "paddle-ocr-local"}), 200


if __name__ == "__main__":
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    result_logger.info("SERVER | started | port=54823 | log_dir=%s", LOG_FOLDER)
    print("OCR Flask Server running at http://0.0.0.0:54823")
    app.run(host="0.0.0.0", port=54823)
