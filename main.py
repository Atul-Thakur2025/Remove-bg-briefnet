# """
# FastAPI jewelry background removal service.

# Critical invariant:
# - Jewelry pixels are never regenerated.
# - Only segmentation masks are manipulated.
# - Final output composites original pixels over a programmatic background.
# """

# from __future__ import annotations

# import io
# import logging
# import mimetypes
# import os
# import time
# import traceback
# import uuid
# from contextlib import asynccontextmanager
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Any, Dict, Optional, Tuple

# # CPU compatibility for older x86 chips (e.g., no AVX2).
# # Set before torch import so dispatcher picks safe kernels.
# os.environ.setdefault("ATEN_CPU_CAPABILITY", "default")
# os.environ.setdefault("OMP_NUM_THREADS", "1")
# os.environ.setdefault("MKL_NUM_THREADS", "1")

# import cv2
# import numpy as np
# import psutil
# import torch
# from fastapi import FastAPI, File, HTTPException, UploadFile
# from fastapi.middleware.cors import CORSMiddleware
# from fastapi.responses import FileResponse, JSONResponse
# from PIL import Image, UnidentifiedImageError
# from pydantic import BaseModel
# from sklearn.cluster import KMeans
# from torchvision import transforms
# from transformers import AutoModelForImageSegmentation
# from ultralytics import YOLO


# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
# )
# logger = logging.getLogger("jewelry-bg-removal")


# MAX_FILE_SIZE_BYTES: int = 20 * 1024 * 1024
# ALLOWED_CONTENT_TYPES: set[str] = {"image/jpeg", "image/png", "image/webp"}
# OUTPUTS_DIR: Path = Path("./outputs")
# BIREFNET_MODEL_ID: str = "ZhengPeng7/BiRefNet"
# YOLO_MODEL_WEIGHTS: str = "yolov8n-seg.pt"

# PALETTE_WARM: Tuple[str, str] = ("#FAFAF7", "#F0EDE6")
# PALETTE_COOL: Tuple[str, str] = ("#F8F9FB", "#ECEEF2")
# PALETTE_DARK: Tuple[str, str] = ("#F2F2F2", "#E8E8E8")
# PALETTE_DEFAULT: Tuple[str, str] = ("#FAFAFA", "#F0F0F0")


# class BiRefNetInferenceError(RuntimeError):
#     """Raised when BiRefNet inference fails."""


# @dataclass
# class ModelState:
#     """Runtime model state loaded once per process."""

#     device: torch.device
#     birefnet_model: AutoModelForImageSegmentation
#     birefnet_transform: transforms.Compose
#     human_detector: YOLO
#     startup_time: float


# class ProcessResponse(BaseModel):
#     """Response schema for /api/process-image."""

#     output_url: str
#     processing_time_ms: float
#     mask_confidence: float
#     jewelry_detected: bool


# class HealthResponse(BaseModel):
#     """Response schema for /api/health."""

#     status: str
#     models_loaded: bool
#     model_id: str
#     human_detector: str
#     gpu_available: bool
#     device: str
#     gpu_name: Optional[str]
#     memory_usage: Dict[str, float]
#     uptime_seconds: float


# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     """Load models once at startup and keep them resident in memory."""
#     OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

#     # Older CPUs can emit NNPACK unsupported-hardware warnings. Disable it explicitly.
#     try:
#         torch.backends.nnpack.set_flags(False)
#         logger.info("NNPACK backend disabled for CPU compatibility.")
#     except Exception:
#         logger.debug("Unable to disable NNPACK backend.", exc_info=True)

#     device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     logger.info("Loading BiRefNet on device=%s", device)

#     birefnet_model: AutoModelForImageSegmentation = AutoModelForImageSegmentation.from_pretrained(
#         BIREFNET_MODEL_ID,
#         trust_remote_code=True,
#     )
#     birefnet_model.to(device)
#     birefnet_model.eval()

#     birefnet_transform: transforms.Compose = transforms.Compose(
#         [
#             transforms.Resize((1024, 1024)),
#             transforms.ToTensor(),
#             transforms.Normalize(
#                 mean=[0.485, 0.456, 0.406],
#                 std=[0.229, 0.224, 0.225],
#             ),
#         ]
#     )

#     logger.info("Loading human detector model=%s", YOLO_MODEL_WEIGHTS)
#     human_detector: YOLO = YOLO(YOLO_MODEL_WEIGHTS)

#     app.state.models = ModelState(
#         device=device,
#         birefnet_model=birefnet_model,
#         birefnet_transform=birefnet_transform,
#         human_detector=human_detector,
#         startup_time=time.time(),
#     )

#     logger.info("Models loaded and ready")
#     try:
#         yield
#     finally:
#         app.state.models = None
#         if torch.cuda.is_available():
#             torch.cuda.empty_cache()


# app = FastAPI(
#     title="Jewelry Background Removal API",
#     version="1.0.0",
#     lifespan=lifespan,
# )

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=[
#         "http://localhost",
#         "http://localhost:3000",
#         "http://127.0.0.1",
#         "http://127.0.0.1:3000",
#         "http://127.0.0.1:5500",
#         "null",
#     ],
#     allow_origin_regex=r"https?://localhost(:\d+)?",
#     allow_credentials=False,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )


# def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
#     """Convert #RRGGBB to RGB tuple."""
#     raw: str = hex_color.lstrip("#")
#     return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)


# def _resolve_file_path(filename: str) -> Path:
#     """Resolve and validate output file path to avoid path traversal."""
#     path: Path = (OUTPUTS_DIR / filename).resolve()
#     outputs_root: Path = OUTPUTS_DIR.resolve()
#     if not str(path).startswith(str(outputs_root)):
#         raise HTTPException(status_code=400, detail="Invalid filename.")
#     return path


# def _validate_upload(file: UploadFile, payload: bytes) -> None:
#     """Validate content type and payload size."""
#     if file.content_type not in ALLOWED_CONTENT_TYPES:
#         raise HTTPException(
#             status_code=400,
#             detail="Unsupported file type. Only JPEG, PNG, and WebP are allowed.",
#         )

#     if not payload:
#         raise HTTPException(status_code=400, detail="Uploaded file is empty.")

#     if len(payload) > MAX_FILE_SIZE_BYTES:
#         raise HTTPException(
#             status_code=413,
#             detail="File exceeds 20MB limit.",
#         )


# def _build_human_mask(
#     state: ModelState,
#     image_rgb: np.ndarray,
#     width: int,
#     height: int,
# ) -> Optional[np.ndarray]:
#     """Detect human regions (person class) and build a union mask in [0, 1]."""
#     try:
#         device_arg: str = "0" if state.device.type == "cuda" else "cpu"
#         results: list[Any] = state.human_detector.predict(
#             source=image_rgb,
#             conf=0.40,
#             classes=[0],
#             imgsz=640,
#             verbose=False,
#             retina_masks=True,
#             device=device_arg,
#         )

#         if not results:
#             return None

#         result: Any = results[0]
#         if result.boxes is None or len(result.boxes) == 0:
#             return None

#         conf: np.ndarray = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
#         keep_indices: np.ndarray = np.where(conf > 0.40)[0]
#         if keep_indices.size == 0:
#             return None

#         mask_human: np.ndarray = np.zeros((height, width), dtype=np.float32)

#         if result.masks is not None and result.masks.data is not None:
#             masks_data: np.ndarray = result.masks.data.detach().cpu().numpy().astype(np.float32)
#             for idx in keep_indices:
#                 if idx < masks_data.shape[0]:
#                     mask_item: np.ndarray = cv2.resize(
#                         masks_data[idx],
#                         (width, height),
#                         interpolation=cv2.INTER_LINEAR,
#                     )
#                     mask_human = np.maximum(mask_human, mask_item)
#         else:
#             boxes_xyxy: np.ndarray = result.boxes.xyxy.detach().cpu().numpy().astype(np.int32)
#             for idx in keep_indices:
#                 x1, y1, x2, y2 = boxes_xyxy[idx]
#                 x1 = max(0, min(width - 1, x1))
#                 x2 = max(0, min(width, x2))
#                 y1 = max(0, min(height - 1, y1))
#                 y2 = max(0, min(height, y2))
#                 if x2 > x1 and y2 > y1:
#                     mask_human[y1:y2, x1:x2] = 1.0

#         mask_human = np.clip(mask_human, 0.0, 1.0)
#         if float(mask_human.max()) <= 0.0:
#             return None

#         return mask_human.astype(np.float32)
#     except Exception:
#         logger.warning("Human detection failed; continuing without human mask.")
#         logger.warning(traceback.format_exc())
#         return None


# def _extract_birefnet_output(output: Any) -> torch.Tensor:
#     """Extract the final logits tensor from BiRefNet output structure."""
#     candidate: Any = output
#     if isinstance(candidate, (list, tuple)):
#         candidate = candidate[-1]

#     if hasattr(candidate, "logits"):
#         candidate = candidate.logits

#     if isinstance(candidate, (list, tuple)):
#         candidate = candidate[-1]

#     if isinstance(candidate, dict):
#         if "logits" in candidate:
#             candidate = candidate["logits"]
#         else:
#             candidate = next(iter(candidate.values()))

#     if not isinstance(candidate, torch.Tensor):
#         raise BiRefNetInferenceError("Unexpected BiRefNet output type.")

#     return candidate


# def _run_birefnet_mask(
#     state: ModelState,
#     image_pil: Image.Image,
#     width: int,
#     height: int,
# ) -> np.ndarray:
#     """Run BiRefNet and return rough jewelry mask as float32 [0, 1]."""
#     try:
#         input_tensor: torch.Tensor = state.birefnet_transform(image_pil).unsqueeze(0).to(state.device)
#         with torch.inference_mode():
#             raw_output: Any = state.birefnet_model(input_tensor)
#         logits: torch.Tensor = _extract_birefnet_output(raw_output)

#         if logits.ndim == 4:
#             pred: torch.Tensor = logits[:, 0, :, :]
#         elif logits.ndim == 3:
#             pred = logits
#         else:
#             raise BiRefNetInferenceError(f"Unexpected logits shape: {tuple(logits.shape)}")

#         probs: torch.Tensor = torch.sigmoid(pred)
#         mask_small: np.ndarray = probs.squeeze(0).detach().float().cpu().numpy().astype(np.float32)
#         mask_full: np.ndarray = cv2.resize(mask_small, (width, height), interpolation=cv2.INTER_LINEAR)
#         return np.clip(mask_full, 0.0, 1.0).astype(np.float32)
#     except BiRefNetInferenceError:
#         raise
#     except Exception as exc:
#         raise BiRefNetInferenceError(f"BiRefNet inference failed: {exc}") from exc


# def _classify_palette(dominant_rgb: np.ndarray) -> Tuple[str, str]:
#     """Map dominant jewelry tone to one of the required background palettes."""
#     r: float = float(dominant_rgb[0])
#     g: float = float(dominant_rgb[1])
#     b: float = float(dominant_rgb[2])

#     luminance: float = 0.299 * r + 0.587 * g + 0.114 * b
#     warmth: float = (r - b) + 0.25 * (r - g)
#     coolness: float = (b - r) + 0.20 * (b - g)

#     if luminance < 85:
#         return PALETTE_DARK
#     if warmth > 22:
#         return PALETTE_WARM
#     if coolness > 16:
#         return PALETTE_COOL
#     return PALETTE_DEFAULT


# def _extract_palette_from_jewelry(
#     image_rgb: np.ndarray,
#     mask_final: np.ndarray,
# ) -> Tuple[Tuple[str, str], np.ndarray]:
#     """Extract dominant jewelry color using KMeans(k=3) and pick palette."""
#     jewelry_pixels: np.ndarray = image_rgb[mask_final >= 0.40]
#     if jewelry_pixels.shape[0] < 50:
#         default_rgb: np.ndarray = np.array(_hex_to_rgb(PALETTE_DEFAULT[0]), dtype=np.float32)
#         return PALETTE_DEFAULT, default_rgb

#     if jewelry_pixels.shape[0] > 12000:
#         sample_idx: np.ndarray = np.random.default_rng(42).choice(
#             jewelry_pixels.shape[0],
#             size=12000,
#             replace=False,
#         )
#         samples: np.ndarray = jewelry_pixels[sample_idx].astype(np.float32)
#     else:
#         samples = jewelry_pixels.astype(np.float32)

#     if samples.shape[0] < 3:
#         default_rgb = np.array(_hex_to_rgb(PALETTE_DEFAULT[0]), dtype=np.float32)
#         return PALETTE_DEFAULT, default_rgb

#     kmeans: KMeans = KMeans(n_clusters=3, random_state=42, n_init=10)
#     labels: np.ndarray = kmeans.fit_predict(samples)
#     centers: np.ndarray = kmeans.cluster_centers_.astype(np.float32)

#     counts: np.ndarray = np.bincount(labels, minlength=3).astype(np.float32)
#     dominant_idx: int = int(np.argmax(counts))
#     dominant_rgb: np.ndarray = centers[dominant_idx]

#     # Dark stones override if a major dark cluster exists.
#     for idx, center in enumerate(centers):
#         weight: float = float(counts[idx] / max(1.0, counts.sum()))
#         lum: float = float(0.299 * center[0] + 0.587 * center[1] + 0.114 * center[2])
#         if weight >= 0.25 and lum < 75:
#             return PALETTE_DARK, center

#     palette: Tuple[str, str] = _classify_palette(dominant_rgb)
#     return palette, dominant_rgb


# def _generate_radial_gradient(
#     width: int,
#     height: int,
#     inner_color: Tuple[int, int, int],
#     outer_color: Tuple[int, int, int],
#     cx_ratio: float = 0.60,
#     cy_ratio: float = 0.40,
#     vignette_opacity: float = 0.30,
# ) -> Image.Image:
#     """Generate a radial gradient with soft Gaussian vignette."""
#     cx: float = width * cx_ratio
#     cy: float = height * cy_ratio

#     y_coords, x_coords = np.mgrid[0:height, 0:width]
#     dx: np.ndarray = x_coords.astype(np.float32) - np.float32(cx)
#     dy: np.ndarray = y_coords.astype(np.float32) - np.float32(cy)
#     dist: np.ndarray = np.sqrt(dx * dx + dy * dy)

#     corners: np.ndarray = np.array(
#         [
#             np.sqrt((0 - cx) ** 2 + (0 - cy) ** 2),
#             np.sqrt((width - cx) ** 2 + (0 - cy) ** 2),
#             np.sqrt((0 - cx) ** 2 + (height - cy) ** 2),
#             np.sqrt((width - cx) ** 2 + (height - cy) ** 2),
#         ],
#         dtype=np.float32,
#     )
#     max_dist: float = float(np.max(corners))
#     t: np.ndarray = np.clip(dist / max_dist, 0.0, 1.0)

#     gradient: np.ndarray = np.empty((height, width, 3), dtype=np.float32)
#     for channel in range(3):
#         gradient[:, :, channel] = (1.0 - t) * inner_color[channel] + t * outer_color[channel]

#     vignette: np.ndarray = np.clip((dist / max_dist) ** 1.6, 0.0, 1.0)
#     vignette = cv2.GaussianBlur(vignette.astype(np.float32), (0, 0), sigmaX=120.0, sigmaY=120.0)
#     darken: np.ndarray = np.clip(vignette * vignette_opacity, 0.0, vignette_opacity)
#     gradient = gradient * (1.0 - darken[..., None])

#     gradient_u8: np.ndarray = np.clip(gradient, 0.0, 255.0).astype(np.uint8)
#     return Image.fromarray(gradient_u8, mode="RGB")


# def _create_drop_shadow(
#     mask_final: np.ndarray,
#     shadow_rgb: Tuple[int, int, int],
#     shift_x: int = 4,
#     shift_y: int = 6,
#     sigma: float = 8.0,
#     opacity: float = 0.25,
# ) -> Image.Image:
#     """Create an RGBA drop-shadow layer from mask."""
#     height, width = mask_final.shape
#     alpha: np.ndarray = np.clip(mask_final * 255.0, 0.0, 255.0).astype(np.uint8)
#     blurred: np.ndarray = cv2.GaussianBlur(alpha, (0, 0), sigmaX=sigma, sigmaY=sigma)

#     transform: np.ndarray = np.array([[1, 0, shift_x], [0, 1, shift_y]], dtype=np.float32)
#     shifted: np.ndarray = cv2.warpAffine(
#         blurred,
#         transform,
#         (width, height),
#         flags=cv2.INTER_LINEAR,
#         borderMode=cv2.BORDER_CONSTANT,
#         borderValue=0,
#     )

#     shadow_alpha: np.ndarray = np.clip(shifted.astype(np.float32) * opacity, 0.0, 255.0).astype(np.uint8)
#     shadow_rgba: np.ndarray = np.zeros((height, width, 4), dtype=np.uint8)
#     shadow_rgba[:, :, 0] = shadow_rgb[0]
#     shadow_rgba[:, :, 1] = shadow_rgb[1]
#     shadow_rgba[:, :, 2] = shadow_rgb[2]
#     shadow_rgba[:, :, 3] = shadow_alpha
#     return Image.fromarray(shadow_rgba, mode="RGBA")


# def _compute_mask_confidence(mask_final: np.ndarray) -> float:
#     """Mean mask value within jewelry bounding-box region."""
#     indices: Tuple[np.ndarray, np.ndarray] = np.where(mask_final >= 0.05)
#     if indices[0].size == 0:
#         return 0.0

#     y_min: int = int(indices[0].min())
#     y_max: int = int(indices[0].max())
#     x_min: int = int(indices[1].min())
#     x_max: int = int(indices[1].max())

#     roi: np.ndarray = mask_final[y_min : y_max + 1, x_min : x_max + 1]
#     if roi.size == 0:
#         return 0.0
#     return float(np.mean(roi))


# def run_pipeline(state: ModelState, image_bytes: bytes) -> Dict[str, Any]:
#     """Run the full segmentation-only jewelry background removal pipeline."""
#     start_ts: float = time.perf_counter()

#     # Step 1: Load and validate image with Pillow. Preserve resolution.
#     try:
#         image_pil_rgb: Image.Image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
#     except UnidentifiedImageError as exc:
#         raise ValueError("Invalid image data. Please upload a valid JPEG/PNG/WebP file.") from exc

#     width, height = image_pil_rgb.size
#     image_np_rgb: np.ndarray = np.array(image_pil_rgb)

#     # Step 2: Human body detection (YOLOv8-nano segmentation).
#     mask_human: Optional[np.ndarray] = _build_human_mask(state, image_np_rgb, width, height)

#     # Step 3: Jewelry segmentation with BiRefNet (rough mask float32 0..1).
#     mask_jewelry_rough: np.ndarray = _run_birefnet_mask(state, image_pil_rgb, width, height)

#     # Required binary threshold at 0.5 (kept for diagnostics/use in refinement).
#     _mask_jewelry_binary: np.ndarray = (mask_jewelry_rough >= 0.50).astype(np.float32)

#     # Step 4: Mask algebra to subtract human regions.
#     if mask_human is not None:
#         mask_final: np.ndarray = mask_jewelry_rough * (1.0 - mask_human)
#     else:
#         mask_final = mask_jewelry_rough.copy()
#     mask_final = np.clip(mask_final, 0.0, 1.0).astype(np.float32)

#     # Step 5: Mask refinement: MORPH_CLOSE + 2px Gaussian blur.
#     binary_u8: np.ndarray = (mask_final >= 0.50).astype(np.uint8) * 255
#     kernel: np.ndarray = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
#     closed_u8: np.ndarray = cv2.morphologyEx(binary_u8, cv2.MORPH_CLOSE, kernel, iterations=1)
#     closed_float: np.ndarray = closed_u8.astype(np.float32) / 255.0
#     mask_refined: np.ndarray = cv2.GaussianBlur(closed_float, (0, 0), sigmaX=2.0, sigmaY=2.0)
#     mask_refined = np.clip(mask_refined, 0.0, 1.0).astype(np.float32)

#     # Step 6: Background generation from dominant jewelry colors via KMeans(k=3).
#     palette, dominant_rgb = _extract_palette_from_jewelry(image_np_rgb, mask_refined)
#     inner_rgb: Tuple[int, int, int] = _hex_to_rgb(palette[0])
#     outer_rgb: Tuple[int, int, int] = _hex_to_rgb(palette[1])
#     background_1920: Image.Image = _generate_radial_gradient(
#         width=1920,
#         height=1080,
#         inner_color=inner_rgb,
#         outer_color=outer_rgb,
#         cx_ratio=0.60,
#         cy_ratio=0.40,
#         vignette_opacity=0.30,
#     )

#     # Step 7: Composite untouched original pixels over resized background.
#     background_rgba: Image.Image = background_1920.resize((width, height), Image.Resampling.LANCZOS).convert("RGBA")
#     original_rgba: Image.Image = image_pil_rgb.convert("RGBA")
#     mask_pil: Image.Image = Image.fromarray(np.clip(mask_refined * 255.0, 0.0, 255.0).astype(np.uint8), mode="L")

#     _output_step7: Image.Image = Image.composite(original_rgba, background_rgba, mask_pil)

#     # Step 8: Post-process with subtle drop shadow beneath jewelry layer.
#     shadow_color: Tuple[int, int, int] = outer_rgb
#     shadow_layer: Image.Image = _create_drop_shadow(
#         mask_final=mask_refined,
#         shadow_rgb=shadow_color,
#         shift_x=4,
#         shift_y=6,
#         sigma=8.0,
#         opacity=0.25,
#     )

#     background_with_shadow: Image.Image = Image.alpha_composite(background_rgba, shadow_layer)
#     jewelry_only_rgba: Image.Image = Image.composite(
#         original_rgba,
#         Image.new("RGBA", (width, height), (0, 0, 0, 0)),
#         mask_pil,
#     )
#     final_rgba: Image.Image = Image.alpha_composite(background_with_shadow, jewelry_only_rgba)

#     # Step 9: Export PNG + WebP with UUID filename.
#     file_id: str = uuid.uuid4().hex
#     png_name: str = f"{file_id}.png"
#     webp_name: str = f"{file_id}.webp"
#     png_path: Path = OUTPUTS_DIR / png_name
#     webp_path: Path = OUTPUTS_DIR / webp_name

#     final_rgba.save(png_path, format="PNG", optimize=True)
#     final_rgba.convert("RGB").save(webp_path, format="WEBP", quality=92, method=6)

#     # Step 10: QA confidence check in jewelry bounding-box region.
#     confidence: float = _compute_mask_confidence(mask_refined)
#     jewelry_detected: bool = confidence >= 0.15

#     processing_time_ms: float = (time.perf_counter() - start_ts) * 1000.0

#     logger.info(
#         "Processed %dx%d image in %.2fms | confidence=%.4f | detected=%s | dominant_rgb=%s",
#         width,
#         height,
#         processing_time_ms,
#         confidence,
#         jewelry_detected,
#         dominant_rgb.astype(np.int32).tolist(),
#     )

#     return {
#         "output_url": f"/outputs/{png_name}",
#         "processing_time_ms": round(processing_time_ms, 2),
#         "mask_confidence": round(confidence, 4),
#         "jewelry_detected": jewelry_detected,
#     }


# @app.post("/api/process-image", response_model=ProcessResponse)
# async def process_image(file: UploadFile = File(...)) -> JSONResponse:
#     """Process uploaded image through segmentation + compositing pipeline."""
#     try:
#         payload: bytes = await file.read()
#         _validate_upload(file, payload)

#         state: Optional[ModelState] = getattr(app.state, "models", None)
#         if state is None:
#             raise HTTPException(status_code=503, detail="Models are not loaded yet.")

#         result: Dict[str, Any] = run_pipeline(state=state, image_bytes=payload)
#         return JSONResponse(content=result)

#     except HTTPException:
#         raise
#     except ValueError as exc:
#         logger.error("Validation error: %s", exc)
#         logger.error(traceback.format_exc())
#         raise HTTPException(status_code=400, detail=str(exc)) from exc
#     except BiRefNetInferenceError as exc:
#         logger.error("BiRefNet inference error: %s", exc)
#         logger.error(traceback.format_exc())
#         raise HTTPException(status_code=500, detail=str(exc)) from exc
#     except Exception as exc:
#         logger.error("Unhandled processing exception: %s", exc)
#         logger.error(traceback.format_exc())
#         raise HTTPException(
#             status_code=500,
#             detail="Internal server error while processing image.",
#         ) from exc


# @app.get("/outputs/{filename}")
# async def get_output_file(filename: str) -> FileResponse:
#     """Serve processed output files."""
#     path: Path = _resolve_file_path(filename)
#     if not path.exists() or not path.is_file():
#         raise HTTPException(status_code=404, detail="Output file not found.")

#     guessed_type: Optional[str]
#     guessed_type, _ = mimetypes.guess_type(str(path))
#     media_type: str = guessed_type or "application/octet-stream"
#     return FileResponse(path=path, media_type=media_type, filename=path.name)


# @app.get("/api/health", response_model=HealthResponse)
# async def health() -> JSONResponse:
#     """Return service health, model status, GPU availability, and memory usage."""
#     vm: psutil._common.svmem = psutil.virtual_memory()
#     state: Optional[ModelState] = getattr(app.state, "models", None)

#     gpu_available: bool = torch.cuda.is_available()
#     gpu_name: Optional[str] = torch.cuda.get_device_name(0) if gpu_available else None

#     payload: Dict[str, Any] = {
#         "status": "ok",
#         "models_loaded": state is not None,
#         "model_id": BIREFNET_MODEL_ID,
#         "human_detector": YOLO_MODEL_WEIGHTS,
#         "gpu_available": gpu_available,
#         "device": str(state.device if state is not None else "uninitialized"),
#         "gpu_name": gpu_name,
#         "memory_usage": {
#             "total_gb": round(vm.total / (1024**3), 2),
#             "available_gb": round(vm.available / (1024**3), 2),
#             "used_gb": round(vm.used / (1024**3), 2),
#             "percent": round(float(vm.percent), 2),
#         },
#         "uptime_seconds": round(time.time() - (state.startup_time if state is not None else time.time()), 2),
#     }

#     if gpu_available:
#         free_mem, total_mem = torch.cuda.mem_get_info(0)
#         payload["memory_usage"].update(
#             {
#                 "gpu_total_gb": round(total_mem / (1024**3), 2),
#                 "gpu_free_gb": round(free_mem / (1024**3), 2),
#             }
#         )

#     return JSONResponse(content=payload)


# if __name__ == "__main__":
#     import uvicorn

#     uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
import io
import threading
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

app = FastAPI()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRANSFORM = transforms.Compose(
    [
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

MODEL: AutoModelForImageSegmentation | None = None
MODEL_LOAD_ERROR: str | None = None
MODEL_LOCK = threading.Lock()


def _get_model() -> AutoModelForImageSegmentation:
    global MODEL, MODEL_LOAD_ERROR

    if MODEL is not None:
        return MODEL

    with MODEL_LOCK:
        if MODEL is not None:
            return MODEL
        if MODEL_LOAD_ERROR is not None:
            raise RuntimeError(MODEL_LOAD_ERROR)

        try:
            # Load BiRefNet from downloaded/cached Hugging Face weights.
            loaded = AutoModelForImageSegmentation.from_pretrained(
                "ZhengPeng7/BiRefNet",
                trust_remote_code=True,
            ).to(DEVICE)
            loaded.eval()
            MODEL = loaded
            return MODEL
        except Exception as exc:
            MODEL_LOAD_ERROR = str(exc)
            raise


def _extract_logits(output: object) -> torch.Tensor:
    candidate = output
    if isinstance(candidate, (list, tuple)):
        candidate = candidate[-1]
    if hasattr(candidate, "logits"):
        candidate = candidate.logits
    if isinstance(candidate, (list, tuple)):
        candidate = candidate[-1]
    if isinstance(candidate, dict):
        candidate = candidate.get("logits", next(iter(candidate.values())))
    if not isinstance(candidate, torch.Tensor):
        raise RuntimeError("Unexpected model output type")
    return candidate


@app.get("/health")
async def health() -> dict[str, str]:
    payload: dict[str, str] = {
        "status": "ok",
        "device": str(DEVICE),
        "model_loaded": "true" if MODEL is not None else "false",
    }
    if MODEL_LOAD_ERROR is not None:
        payload["model_error"] = MODEL_LOAD_ERROR
    return payload


@app.post("/remove-bg")
async def remove_bg(image: UploadFile = File(...)):
    try:
        model = _get_model()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model unavailable: {exc}") from exc

    contents = await image.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty image file")

    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Invalid image") from exc

    width, height = img.size
    input_tensor = TRANSFORM(img).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        logits = _extract_logits(model(input_tensor))
        if logits.ndim == 4:
            pred = logits[:, 0, :, :]
        elif logits.ndim == 3:
            pred = logits
        else:
            raise HTTPException(status_code=500, detail=f"Unexpected logits shape: {tuple(logits.shape)}")
        mask = torch.sigmoid(pred).squeeze(0).detach().cpu().numpy().astype(np.float32)

    mask_u8 = (np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)
    alpha = Image.fromarray(mask_u8, mode="L").resize((width, height), Image.Resampling.BILINEAR)

    rgba = img.convert("RGBA")
    rgba_arr = np.array(rgba, dtype=np.uint8)
    rgba_arr[:, :, 3] = np.array(alpha, dtype=np.uint8)
    output = Image.fromarray(rgba_arr, mode="RGBA")

    buffer = io.BytesIO()
    output.save(buffer, format="PNG")
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="image/png")
