import os
import shutil
from pathlib import Path
from typing import Any

from brainboost_data_source_logger_package.BBLogger import BBLogger
from subjective_abstract_data_source_package import SubjectiveDataSource


BOOLEAN_TRUE = {"true", "1", "yes", "on"}
BOOLEAN_FALSE = {"false", "0", "no", "off"}
SUPPORTED_ENGINES = {"easyocr", "tesseract"}


class SubjectiveOcrDataSource(SubjectiveDataSource):
    """Extract text from a local image file using EasyOCR or Tesseract."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        conn = getattr(self, "_connection", {}) or {}

        self.engine = self._normalize_engine(conn.get("engine", "easyocr"))
        self.easyocr_languages = self._parse_language_codes(
            conn.get("easyocr_languages"),
            default=["en"],
        )
        self.easyocr_gpu = self._coerce_bool(conn.get("easyocr_gpu"), default=False)

        self.tesseract_cmd = str(conn.get("tesseract_cmd") or "").strip()
        self.tesseract_languages = self._parse_language_codes(
            conn.get("tesseract_languages"),
            default=["eng"],
        )
        self.tesseract_psm = self._coerce_int(
            conn.get("tesseract_psm"),
            default=3,
            minimum=0,
            maximum=13,
        )
        self.tesseract_oem = self._coerce_int(
            conn.get("tesseract_oem"),
            default=3,
            minimum=0,
            maximum=3,
        )

        self._easyocr_reader = None

    @classmethod
    def connection_schema(cls) -> dict:
        return {
            "engine": {
                "type": "select",
                "label": "OCR Engine",
                "description": "Choose the OCR backend used by run().",
                "required": True,
                "default": "easyocr",
                "options": ["easyocr", "tesseract"],
            },
            "easyocr_languages": {
                "type": "text",
                "label": "EasyOCR Languages",
                "description": "Comma-separated EasyOCR language codes, for example: en or en,es.",
                "required": False,
                "default": "en",
                "placeholder": "en,es",
            },
            "easyocr_gpu": {
                "type": "bool",
                "label": "EasyOCR GPU",
                "description": "Enable GPU acceleration for EasyOCR when the runtime supports it.",
                "required": False,
                "default": False,
            },
            "tesseract_cmd": {
                "type": "file_path",
                "label": "Tesseract Executable",
                "description": "Optional full path to tesseract.exe. Leave blank to use PATH.",
                "required": False,
                "placeholder": r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            },
            "tesseract_languages": {
                "type": "text",
                "label": "Tesseract Languages",
                "description": "Comma-separated Tesseract language codes, for example: eng or eng,spa.",
                "required": False,
                "default": "eng",
                "placeholder": "eng,spa",
            },
            "tesseract_psm": {
                "type": "int",
                "label": "Tesseract PSM",
                "description": "Page segmentation mode passed to Tesseract.",
                "required": False,
                "default": 3,
                "min": 0,
                "max": 13,
            },
            "tesseract_oem": {
                "type": "int",
                "label": "Tesseract OEM",
                "description": "OCR engine mode passed to Tesseract.",
                "required": False,
                "default": 3,
                "min": 0,
                "max": 3,
            },
        }

    @classmethod
    def request_schema(cls) -> dict:
        return {
            "path": {
                "type": "file_path",
                "label": "Image Path",
                "description": "Path to the local image file to run through OCR.",
                "required": True,
                "placeholder": r"C:\path\to\image.png",
            }
        }

    @classmethod
    def output_schema(cls) -> dict:
        return {
            "text": {
                "type": "text",
                "label": "Text",
                "description": "Text extracted from the input image.",
            }
        }

    @classmethod
    def icon(cls) -> str:
        icon_path = os.path.join(os.path.dirname(__file__), "icon.svg")
        try:
            with open(icon_path, "r", encoding="utf-8") as handle:
                return handle.read()
        except Exception as exc:
            BBLogger.log(f"Error reading icon file: {exc}")
            return ""

    def run(self, request: dict) -> dict:
        request = self._normalize_request(request)

        try:
            image_path = self._resolve_image_path(request)
            engine = self._resolve_engine(request)

            BBLogger.log(f"OCR request started. engine={engine}, path={image_path}")

            if engine == "easyocr":
                text = self._run_easyocr(image_path)
            else:
                text = self._run_tesseract(image_path)

            return {"text": text}
        except Exception as exc:
            BBLogger.log(f"OCR request failed: {exc}")
            return {"text": ""}

    def _run_easyocr(self, image_path: Path) -> str:
        try:
            import easyocr
        except ImportError as exc:
            raise RuntimeError("EasyOCR is not installed in the datasource environment.") from exc

        if self._easyocr_reader is None:
            model_dir = self._safe_connection_temp_dir()
            if model_dir:
                self._easyocr_reader = easyocr.Reader(
                    self.easyocr_languages,
                    gpu=self.easyocr_gpu,
                    model_storage_directory=model_dir,
                )
            else:
                self._easyocr_reader = easyocr.Reader(
                    self.easyocr_languages,
                    gpu=self.easyocr_gpu,
                )

        result = self._easyocr_reader.readtext(str(image_path), detail=0)
        return self._normalize_ocr_result(result)

    def _run_tesseract(self, image_path: Path) -> str:
        try:
            from PIL import Image
            import pytesseract
        except ImportError as exc:
            raise RuntimeError("Tesseract OCR dependencies are not installed in the datasource environment.") from exc

        pytesseract.pytesseract.tesseract_cmd = self._resolve_tesseract_command()
        tesseract_config = f"--oem {self.tesseract_oem} --psm {self.tesseract_psm}"
        language_string = "+".join(self.tesseract_languages)

        with Image.open(image_path) as image:
            if image.mode == "RGBA":
                image = image.convert("RGB")
            elif image.mode not in {"RGB", "L"}:
                image = image.convert("RGB")

            text = pytesseract.image_to_string(
                image,
                lang=language_string,
                config=tesseract_config,
            )

        return self._normalize_ocr_result(text)

    def _resolve_image_path(self, request: dict[str, Any]) -> Path:
        raw_path = self._resolve_request_value(request, "path", "image_path", "file_path")
        if raw_path in (None, ""):
            raise ValueError("OCR request requires a non-empty image path.")

        candidate = Path(str(raw_path)).expanduser()
        candidates: list[Path] = []

        if candidate.is_absolute():
            candidates.append(candidate)
        else:
            for base_dir in self._candidate_base_dirs():
                candidates.append(base_dir / candidate)
            candidates.append(candidate)

        for path in candidates:
            if path.is_file():
                return path.resolve()

        raise FileNotFoundError(f"Image file not found: {raw_path}")

    def _resolve_engine(self, request: dict[str, Any]) -> str:
        raw_engine = self._resolve_request_value(request, "engine", "ocr_engine")
        if raw_engine in (None, ""):
            return self.engine
        return self._normalize_engine(raw_engine)

    def _resolve_tesseract_command(self) -> str:
        if self.tesseract_cmd:
            candidate = Path(self.tesseract_cmd).expanduser()
            if not candidate.is_file():
                raise FileNotFoundError(f"Tesseract executable not found: {candidate}")
            return str(candidate.resolve())

        detected_command = shutil.which("tesseract")
        if detected_command:
            return detected_command

        raise RuntimeError(
            "Tesseract mode requires the Tesseract executable to be installed and available in PATH "
            "or configured via tesseract_cmd."
        )

    def _candidate_base_dirs(self) -> list[Path]:
        base_dirs: list[Path] = []
        for raw_dir in (
            getattr(self, "input_dir", ""),
            getattr(self, "scratch_dir", ""),
            getattr(self, "output_dir", ""),
        ):
            if not raw_dir:
                continue
            try:
                base_path = Path(raw_dir).expanduser().resolve()
            except Exception:
                continue
            if base_path not in base_dirs:
                base_dirs.append(base_path)

        cwd = Path.cwd().resolve()
        if cwd not in base_dirs:
            base_dirs.append(cwd)

        return base_dirs

    def _safe_connection_temp_dir(self) -> str:
        try:
            temp_dir = self.get_connection_temp_dir()
        except Exception:
            temp_dir = ""

        if not temp_dir:
            return ""

        Path(temp_dir).mkdir(parents=True, exist_ok=True)
        return str(Path(temp_dir).resolve())

    def _normalize_ocr_result(self, value: Any) -> str:
        if value in (None, ""):
            return ""

        if isinstance(value, str):
            return value.strip()

        segments: list[str] = []
        for item in value:
            if isinstance(item, str):
                segment = item.strip()
            elif isinstance(item, (list, tuple)) and len(item) > 1:
                segment = str(item[1]).strip()
            else:
                segment = str(item).strip()

            if segment:
                segments.append(segment)

        return "\n".join(segments).strip()

    def _normalize_request(self, request: Any) -> dict[str, Any]:
        if request is None:
            return {}
        if isinstance(request, dict):
            return request
        if isinstance(request, str):
            return {"path": request}
        raise ValueError("OCR request must be a dict or a string path.")

    def _resolve_request_value(self, request: dict[str, Any], *keys: str) -> Any:
        for key in keys:
            value = request.get(key)
            if value not in (None, ""):
                return value
        return None

    def _parse_language_codes(self, value: Any, *, default: list[str]) -> list[str]:
        if value in (None, ""):
            return list(default)

        if isinstance(value, str):
            normalized = value.replace("+", ",").replace(";", ",")
            codes = [part.strip() for part in normalized.split(",") if part.strip()]
        elif isinstance(value, (list, tuple, set)):
            codes = [str(part).strip() for part in value if str(part).strip()]
        else:
            raise ValueError("Language configuration must be a string or sequence of strings.")

        return codes or list(default)

    def _normalize_engine(self, value: Any) -> str:
        engine = str(value or "").strip().lower().replace("-", "").replace("_", "")
        aliases = {
            "easyocr": "easyocr",
            "easy": "easyocr",
            "tesseract": "tesseract",
        }
        normalized = aliases.get(engine)
        if normalized not in SUPPORTED_ENGINES:
            raise ValueError("OCR engine must be either 'easyocr' or 'tesseract'.")
        return normalized

    @staticmethod
    def _coerce_bool(value: Any, *, default: bool) -> bool:
        if value in (None, ""):
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in BOOLEAN_TRUE:
                return True
            if normalized in BOOLEAN_FALSE:
                return False
        return bool(value)

    @staticmethod
    def _coerce_int(
        value: Any,
        *,
        default: int,
        minimum: int | None = None,
        maximum: int | None = None,
    ) -> int:
        if value in (None, ""):
            result = default
        else:
            result = int(value)

        if minimum is not None and result < minimum:
            raise ValueError(f"Integer value must be greater than or equal to {minimum}.")
        if maximum is not None and result > maximum:
            raise ValueError(f"Integer value must be less than or equal to {maximum}.")
        return result
