# Manual Testing Guide

A quick way to verify the OCR service is working.

## 1. Health Check

```bash
curl http://localhost:54823/api/health
```

Expected response:

```json
{"status": "ok", "service": "OCR API", "model": "paddle-ocr-local"}
```

## 2. Recognize a Local Image

```bash
curl -X POST http://localhost:54823/api/ocr \
  -F "image=@samples/sample.jpg"
```

## 3. Recognize an Image by URL

```bash
curl "http://localhost:54823/api/ocr?url=http://<your-host>/path/to/image.jpg"
```

## 4. Recognize an Image by Local Path

```bash
curl "http://localhost:54823/api/ocr?path=/absolute/path/to/image.jpg"
```

## 5. Web Frontend

Open http://localhost:54823 in a browser, upload an image from the `samples/` folder, and click **Start Recognition**.
