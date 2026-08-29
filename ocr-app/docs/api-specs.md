# API Field Specification

This document describes the fields returned by the `/api/ocr` endpoint.

## Command

```bash
curl -X POST http://localhost:54823/api/ocr \
  -F "image=@samples/sample.jpg"
```

Or with a remote URL:

```bash
curl "http://localhost:54823/api/ocr?url=http://<your-host>/path/to/image.jpg"
```

## Success Response

| Field                       | Type   | Description                                             |
|-----------------------------|--------|---------------------------------------------------------|
| status                      | string | `success`                                               |
| device_count                | int    | Number of recognized targets                            |
| extracted_data              | array  | List of recognition results                             |
| extracted_data[].display_value | string | Concatenated full recognized text                     |
| extracted_data[].device_index | int  | Device index (1-based)                                  |
| extracted_data[].parameter_type | string | Parameter type (e.g. `temperature`, `voltage`)        |
| extracted_data[].unit       | string | Unit of the value, or `none` if not detected            |
| extracted_data[].confident  | bool   | Whether the result is high-confidence (score >= 0.8)    |

## Error Response

| Field          | Type   | Description         |
|----------------|--------|---------------------|
| status         | string | `error`             |
| device_count   | int    | `0`                 |
| extracted_data | array  | `[]`                |
| error_message  | string | Reason for the error|
