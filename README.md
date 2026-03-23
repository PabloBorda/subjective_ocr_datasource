# Subjective OCR Data Source

Subjective v2 datasource that extracts text from a local image file.

## Ports

- Input port: `path`
- Output port: `text`

## Connection Fields

- `engine`: `easyocr` or `tesseract`
- `easyocr_languages`: comma-separated EasyOCR language codes
- `easyocr_gpu`: enables GPU mode for EasyOCR
- `tesseract_cmd`: optional full path to the Tesseract executable
- `tesseract_languages`: comma-separated Tesseract language codes
- `tesseract_psm`: Tesseract page segmentation mode
- `tesseract_oem`: Tesseract OCR engine mode

## Notes

- EasyOCR downloads model files on first use.
- Tesseract mode requires the native Tesseract executable to be installed locally.
