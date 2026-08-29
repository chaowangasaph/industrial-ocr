# Industrial Image OCR System

A Flask application for character recognition on industrial equipment images, built on PaddleOCR. Runs locally without any API key.

## Features

- Upload images (JPG/PNG/BMP/WEBP) and automatically recognize digits, letters, and codes
- Returns structured JSON with the value, type, unit, and confidence for each recognized target
- Provides a polished web frontend plus a RESTful API

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Start the Server

The OCR models are downloaded automatically on first run.

```bash
python app.py
```

Then visit http://localhost:54823

## API Documentation

### POST /api/ocr

Upload an image for OCR recognition.

**Request (multipart/form-data)**

| Field | Type | Description  |
|-------|------|--------------|
| image | file | Image file   |

**Successful Response**

```json
{
  "status": "success",
  "device_count": 2,
  "extracted_data": [
    {
      "device_index": 1,
      "display_value": "4DG FS 2000-1",
      "parameter_type": "equipment_label",
      "unit": "none",
      "confident": true
    }
  ]
}
```

**Error Response**

```json
{
  "status": "error",
  "device_count": 0,
  "extracted_data": [],
  "error_message": "No recognizable equipment or alphanumeric displays found in the image."
}
```

### GET /api/health

Health check endpoint.

## cURL Examples

Upload an image file:

```bash
curl -X POST http://localhost:54823/api/ocr \
  -F "image=@samples/sample.jpg"
```

Recognize an image by URL:

```bash
curl "http://localhost:54823/api/ocr?url=http://example.com/image.jpg"
```

## Project Structure

```
ocr-app/
├── app.py                 # Flask application & OCR logic
├── templates/
│   └── index.html         # Web frontend
├── samples/
│   └── sample.jpg         # Sample test image
├── docs/
│   ├── api-specs.md       # API field specification
│   └── testing.md         # Manual testing guide
├── requirements.txt
└── README.md
```

## License

MIT
