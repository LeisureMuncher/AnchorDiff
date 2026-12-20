
from __future__ import annotations

import ast
import gc
import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image







def _cfg(obj: Any, name: str, default: Any = None) -> Any:
    
    return getattr(obj, name, default) if obj is not None else default


def _clamp(value: float, low: float, high: float) -> float:
    return max(float(low), min(float(high), float(value)))


def _safe_float(value: Any, default: float) -> float:
    try:
        if isinstance(value, str):
            match = re.search(r"[-+]?\d*\.?\d+", value)
            if match is None:
                return float(default)
            value = match.group(0)
        result = float(value)
        return result if math.isfinite(result) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(value: Any, default: int) -> int:
    return int(round(_safe_float(value, float(default))))


def _normalize_input_tensor(image: torch.Tensor) -> torch.Tensor:
    
    if not isinstance(image, torch.Tensor):
        raise TypeError(f"image must be torch.Tensor, got {type(image).__name__}")

    tensor = image.detach().float()
    if tensor.dim() == 4:
        if tensor.size(0) != 1:
            raise ValueError(
                f"LLaVA PCE expects batch size 1, got shape {tuple(tensor.shape)}"
            )
        tensor = tensor[0]
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 3:
        raise ValueError(f"Unsupported image tensor shape: {tuple(tensor.shape)}")
    if tensor.size(0) not in {1, 3}:
        raise ValueError(f"Expected 1 or 3 channels, got {tensor.size(0)}")

    finite = torch.isfinite(tensor)
    if not bool(finite.all()):
        tensor = torch.nan_to_num(tensor, nan=0.0, posinf=1.0, neginf=0.0)

    min_value = float(tensor.min().item())
    max_value = float(tensor.max().item())

    
    if min_value < -0.01 and max_value <= 1.01 and min_value >= -1.05:
        tensor = (tensor + 1.0) / 2.0
    
    elif max_value > 1.5 and max_value <= 255.5 and min_value >= 0.0:
        tensor = tensor / 255.0
    elif min_value < -0.01 or max_value > 1.01:
        raise ValueError(
            "Unsupported image value range: "
            f"min={min_value:.6f}, max={max_value:.6f}. "
            "Expected [0,1], [-1,1], or [0,255]."
        )

    return tensor.clamp(0.0, 1.0)


def _to_rgb(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.size(0) == 1:
        return tensor.repeat(3, 1, 1)
    return tensor[:3]


def tensor_to_pil(image: torch.Tensor) -> Image.Image:
    
    tensor = _to_rgb(_normalize_input_tensor(image)).cpu()
    array = (
        tensor.permute(1, 2, 0).numpy().clip(0.0, 1.0) * 255.0 + 0.5
    ).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")







def compute_image_statistics(image: torch.Tensor) -> Dict[str, float]:
    
    tensor = _normalize_input_tensor(image).cpu()
    if tensor.size(0) >= 3:
        rgb = tensor[:3]
        luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    else:
        luminance = tensor[0]

    flat = luminance.flatten()
    if flat.numel() == 0:
        return {
            "mean_luminance": 0.0,
            "std_luminance": 0.0,
            "p01_luminance": 0.0,
            "p05_luminance": 0.0,
            "p50_luminance": 0.0,
            "p95_luminance": 0.0,
            "p99_luminance": 0.0,
            "dark_ratio_005": 1.0,
            "dark_ratio_010": 1.0,
            "bright_ratio_090": 0.0,
            "bright_ratio_098": 0.0,
            "dynamic_range_90": 0.0,
        }

    quantile_tensor = torch.tensor(
        [0.01, 0.05, 0.50, 0.95, 0.99], dtype=flat.dtype
    )
    p01, p05, p50, p95, p99 = torch.quantile(flat, quantile_tensor)
    return {
        "mean_luminance": float(flat.mean().item()),
        "std_luminance": float(flat.std(unbiased=False).item()),
        "p01_luminance": float(p01.item()),
        "p05_luminance": float(p05.item()),
        "p50_luminance": float(p50.item()),
        "p95_luminance": float(p95.item()),
        "p99_luminance": float(p99.item()),
        "dark_ratio_005": float((flat < 0.05).float().mean().item()),
        "dark_ratio_010": float((flat < 0.10).float().mean().item()),
        "bright_ratio_090": float((flat > 0.90).float().mean().item()),
        "bright_ratio_098": float((flat > 0.98).float().mean().item()),
        "dynamic_range_90": float(max(0.0, p95.item() - p05.item())),
        
        "dark_ratio": float((flat < 0.10).float().mean().item()),
        "bright_ratio": float((flat > 0.90).float().mean().item()),
    }


def compute_photometric_scores(stats: Mapping[str, float]) -> Dict[str, float]:
    
    mean = float(stats.get("mean_luminance", 0.0))
    p05 = float(stats.get("p05_luminance", 0.0))
    p95 = float(stats.get("p95_luminance", 0.0))
    p99 = float(stats.get("p99_luminance", p95))
    dark005 = float(stats.get("dark_ratio_005", 0.0))
    dark010 = float(stats.get("dark_ratio_010", stats.get("dark_ratio", 0.0)))
    bright090 = float(stats.get("bright_ratio_090", stats.get("bright_ratio", 0.0)))
    bright098 = float(stats.get("bright_ratio_098", 0.0))

    
    
    mean_darkness = _clamp((0.40 - mean) / 0.35, 0.0, 1.0)
    upper_darkness = _clamp((0.65 - p95) / 0.60, 0.0, 1.0)
    low_light = 100.0 * _clamp(
        0.50 * mean_darkness + 0.30 * upper_darkness + 0.20 * dark010,
        0.0,
        1.0,
    )

    
    p05_clipping = _clamp((0.08 - p05) / 0.08, 0.0, 1.0)
    shadow_clipping = 100.0 * _clamp(
        0.55 * dark005 + 0.25 * dark010 + 0.20 * p05_clipping,
        0.0,
        1.0,
    )

    
    
    
    bright_mass_90 = _clamp(bright090 / 0.08, 0.0, 1.0)
    bright_mass_98 = _clamp(bright098 / 0.02, 0.0, 1.0)
    p99_risk = _clamp((p99 - 0.85) / 0.15, 0.0, 1.0)
    highlight = 100.0 * _clamp(
        0.45 * bright_mass_90 + 0.35 * bright_mass_98 + 0.20 * p99_risk,
        0.0,
        1.0,
    )

    return {
        "low_light_score": float(low_light),
        "shadow_clipping": float(shadow_clipping),
        "highlight_risk": float(highlight),
    }


def build_llava_analysis_image(
    image: torch.Tensor,
    mode: str = "enhanced",
    target_mean: float = 0.32,
    max_gain: float = 4.0,
    gamma: float = 0.85,
) -> Image.Image:
    
    tensor = _to_rgb(_normalize_input_tensor(image)).cpu()
    mode = str(mode).strip().lower()
    if mode not in {"original", "enhanced", "composite"}:
        raise ValueError(
            "analysis_image_mode must be 'original', 'enhanced', or 'composite'"
        )
    if mode == "original":
        return tensor_to_pil(tensor)

    luminance = 0.2126 * tensor[0] + 0.7152 * tensor[1] + 0.0722 * tensor[2]
    mean = float(luminance.mean().item())
    gain = _clamp(target_mean / max(mean, 1e-4), 1.0, max_gain)
    diagnostic = (tensor * gain).clamp(0.0, 1.0)
    diagnostic = diagnostic.clamp(min=1e-6).pow(float(gamma)).clamp(0.0, 1.0)

    output = diagnostic if mode == "enhanced" else torch.cat([tensor, diagnostic], dim=2)
    array = (
        output.permute(1, 2, 0).numpy().clip(0.0, 1.0) * 255.0 + 0.5
    ).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")







@dataclass
class PCEParameters:
    apply_pce: bool
    indicator: float
    outer_iters: int
    inner_iters: List[int]
    source: str = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DegradationAssessment:
    
    image_name: str
    low_light_score: float
    blur_score: float
    noise_score: float
    highlight_risk: float
    illumination_nonuniformity: float
    shadow_clipping: float
    llava_apply_pce: bool
    llava_indicator: float
    llava_outer_iters: int
    llava_inner_iters: List[int]
    reason: str
    raw_response: str
    image_statistics: Dict[str, float] = field(default_factory=dict)
    parameters: Optional[PCEParameters] = None
    parse_ok: bool = True
    error: Optional[str] = None

    
    blur_level: str = "uncertain"
    noise_level: str = "uncertain"
    illumination_level: str = "uncertain"
    blur_evidence: str = ""
    noise_evidence: str = ""
    illumination_evidence: str = ""
    photometric_source: str = "measured_statistics"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LLaVAOutputError(ValueError):
    pass







class LLaVAPCEController:
    

    _BLUR_LEVEL_TO_SCORE = {
        "none": 0.0,
        "mild": 30.0,
        "moderate": 60.0,
        "severe": 90.0,
        "uncertain": 50.0,
    }
    _NOISE_LEVEL_TO_SCORE = _BLUR_LEVEL_TO_SCORE
    _ILLUM_LEVEL_TO_SCORE = {
        "uniform": 0.0,
        "slightly_nonuniform": 50.0,
        "strongly_nonuniform": 90.0,
        "uncertain": 50.0,
    }

    def __init__(self, config: Any, data_config: Any = None):
        self.config = config
        self.data_config = data_config
        self.enabled = bool(_cfg(config, "enabled", False))

        
        self.model_path = str(
            _cfg(config, "model_path", "llava_v1.5_7b_qinstruct")
        )
        self.model_base = _cfg(config, "model_base", None)
        if isinstance(self.model_base, str) and self.model_base.strip().lower() in {
            "", "none", "null"
        }:
            self.model_base = None
        self.conv_mode = str(_cfg(config, "conv_mode", "llava_v1"))
        self.device_map = _cfg(config, "device_map", "auto")
        self.temperature = max(0.0, float(_cfg(config, "temperature", 0.0)))
        self.retry_temperature = max(0.0, float(_cfg(config, "retry_temperature", 0.20)))
        self.top_p = _clamp(float(_cfg(config, "top_p", 1.0)), 0.0, 1.0)
        self.num_beams = max(1, int(_cfg(config, "num_beams", 1)))
        self.max_new_tokens = max(96, int(_cfg(config, "max_new_tokens", 256)))
        self.max_assessment_attempts = max(
            1, int(_cfg(config, "max_assessment_attempts", 2))
        )
        self.offline = bool(_cfg(config, "offline", True))
        self.fail_on_error = bool(_cfg(config, "fail_on_error", False))

        
        self.baseline_indicator = float(_cfg(data_config, "INDICATOR", 0.4))
        self.baseline_outer = max(1, int(_cfg(data_config, "OUTER_ITERN", 3)))
        configured_inner = _cfg(data_config, "INNER_ITERN", [3, 3, 3])
        if not isinstance(configured_inner, (list, tuple)) or not configured_inner:
            configured_inner = [3]
        baseline_inner = [max(1, _safe_int(value, 3)) for value in configured_inner]
        if len(baseline_inner) < self.baseline_outer:
            baseline_inner.extend(
                [baseline_inner[-1]] * (self.baseline_outer - len(baseline_inner))
            )
        self.baseline_inner = baseline_inner[: self.baseline_outer]

        
        delta_limit = max(0.0, float(_cfg(config, "indicator_delta_limit", 0.06)))
        configured_min = float(
            _cfg(config, "stable_min_indicator", self.baseline_indicator - delta_limit)
        )
        configured_max = float(
            _cfg(config, "stable_max_indicator", self.baseline_indicator + delta_limit)
        )
        if configured_min > configured_max:
            configured_min, configured_max = configured_max, configured_min
        self.stable_min_indicator = configured_min
        self.stable_max_indicator = configured_max

        
        self.photometric_gain = float(_cfg(config, "photometric_gain", 0.075))
        self.photometric_center = _clamp(
            float(_cfg(config, "photometric_center", 0.55)), 0.0, 1.0
        )
        self.photo_delta_min = float(_cfg(config, "photo_delta_min", -0.025))
        self.photo_delta_max = float(_cfg(config, "photo_delta_max", 0.035))
        self.clipping_bonus_max = max(
            0.0, float(_cfg(config, "clipping_bonus_max", 0.010))
        )
        self.extreme_dark_bonus = max(
            0.0, float(_cfg(config, "extreme_dark_bonus", 0.008))
        )
        self.highlight_penalty = max(
            0.0, float(_cfg(config, "highlight_penalty", 0.015))
        )
        self.blur_penalty = max(0.0, float(_cfg(config, "blur_penalty", 0.008)))
        self.noise_penalty = max(0.0, float(_cfg(config, "noise_penalty", 0.010)))
        self.nonuniform_penalty = max(
            0.0, float(_cfg(config, "nonuniform_penalty", 0.006))
        )

        
        
        self.always_apply_pce = bool(_cfg(config, "always_apply_pce", True))
        self.skip_mean_above = float(_cfg(config, "skip_mean_above", 0.50))
        self.skip_dark_ratio_below = float(_cfg(config, "skip_dark_ratio_below", 0.05))

        
        self.fallback_mode = str(_cfg(config, "fallback_mode", "fixed_baseline")).lower()
        if self.fallback_mode not in {"fixed_baseline", "statistics_only"}:
            raise ValueError(
                "brightness_calibration.fallback_mode must be 'fixed_baseline' or 'statistics_only'"
            )

        self.analysis_image_mode = str(
            _cfg(config, "analysis_image_mode", "enhanced")
        ).strip().lower()
        if self.analysis_image_mode not in {"original", "enhanced", "composite"}:
            raise ValueError(
                "brightness_calibration.analysis_image_mode must be original, enhanced, or composite"
            )
        self.diagnostic_target_mean = float(
            _cfg(config, "diagnostic_target_mean", 0.32)
        )
        self.diagnostic_max_gain = float(_cfg(config, "diagnostic_max_gain", 4.0))
        self.diagnostic_gamma = float(_cfg(config, "diagnostic_gamma", 0.85))

        self.tokenizer = None
        self.model = None
        self.image_processor = None
        self.context_len = None
        self._imports: Dict[str, Any] = {}
        self._fatal_load_error: Optional[Exception] = None

    
    
    

    def load(self) -> None:
        if not self.enabled or self.model is not None:
            return
        if self._fatal_load_error is not None:
            raise RuntimeError("LLaVA loading previously failed in this run") from self._fatal_load_error
        if not os.path.isdir(self.model_path):
            error = FileNotFoundError(
                f"Local LLaVA model directory does not exist: {self.model_path}"
            )
            self._fatal_load_error = error
            raise error

        if self.offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        try:
            from llava.constants import (
                DEFAULT_IMAGE_TOKEN,
                DEFAULT_IM_END_TOKEN,
                DEFAULT_IM_START_TOKEN,
                IMAGE_TOKEN_INDEX,
            )
            from llava.conversation import conv_templates
            from llava.mm_utils import (
                get_model_name_from_path,
                process_images,
                tokenizer_image_token,
            )
            from llava.model.builder import load_pretrained_model
        except Exception as exc:  
            error = RuntimeError(
                "Failed to import LLaVA. Activate the correct environment and verify `import llava`."
            )
            self._fatal_load_error = error
            raise error from exc

        model_name = get_model_name_from_path(self.model_path)
        kwargs: Dict[str, Any] = {
            "model_path": self.model_path,
            "model_base": self.model_base,
            "model_name": model_name,
            "device_map": self.device_map,
        }
        if bool(_cfg(self.config, "load_8bit", False)):
            kwargs["load_8bit"] = True
        if bool(_cfg(self.config, "load_4bit", False)):
            kwargs["load_4bit"] = True

        try:
            loaded = load_pretrained_model(**kwargs)
        except Exception as exc:
            self._fatal_load_error = exc
            raise

        if not isinstance(loaded, (tuple, list)) or len(loaded) < 3:
            error = RuntimeError("Unexpected return value from load_pretrained_model")
            self._fatal_load_error = error
            raise error

        self.tokenizer = loaded[0]
        self.model = loaded[1]
        self.image_processor = loaded[2]
        self.context_len = loaded[3] if len(loaded) > 3 else None

        if self.tokenizer is None or self.model is None or self.image_processor is None:
            error = RuntimeError(
                "Incomplete LLaVA load: tokenizer/model/image_processor contains None"
            )
            self._fatal_load_error = error
            raise error

        get_vision_tower = getattr(self.model, "get_vision_tower", None)
        if not callable(get_vision_tower) or get_vision_tower() is None:
            error = RuntimeError(
                "The loaded checkpoint has no usable vision tower. Verify model_path/model_base."
            )
            self._fatal_load_error = error
            raise error

        self.model.eval()
        self._imports = {
            "DEFAULT_IMAGE_TOKEN": DEFAULT_IMAGE_TOKEN,
            "DEFAULT_IM_START_TOKEN": DEFAULT_IM_START_TOKEN,
            "DEFAULT_IM_END_TOKEN": DEFAULT_IM_END_TOKEN,
            "IMAGE_TOKEN_INDEX": IMAGE_TOKEN_INDEX,
            "conv_templates": conv_templates,
            "process_images": process_images,
            "tokenizer_image_token": tokenizer_image_token,
        }

    def close(self) -> None:
        
        self.tokenizer = None
        self.image_processor = None
        self.context_len = None
        self._imports.clear()
        model = self.model
        self.model = None
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

    def _model_input_device(self) -> torch.device:
        if self.model is None:
            raise RuntimeError("LLaVA model is not loaded")
        device = getattr(self.model, "device", None)
        if device is not None and str(device) != "meta":
            return torch.device(device)
        for parameter in self.model.parameters():
            if parameter.device.type != "meta":
                return parameter.device
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def _image_dtype(self, device: torch.device) -> torch.dtype:
        requested = str(_cfg(self.config, "image_dtype", "auto")).lower()
        if requested in {"float16", "fp16", "half"}:
            return torch.float16
        if requested in {"bfloat16", "bf16"}:
            return torch.bfloat16
        if requested in {"float32", "fp32"}:
            return torch.float32
        if device.type == "cuda":
            dtype = getattr(self.model, "dtype", torch.float16)
            return dtype if dtype in {torch.float16, torch.bfloat16} else torch.float16
        return torch.float32

    
    
    

    def _build_question(self, retry_feedback: Optional[str] = None) -> str:
        retry = ""
        if retry_feedback:
            retry = (
                "\nThe previous answer was invalid for this reason: "
                f"{retry_feedback}\nReassess independently and do not repeat it."
            )

        if self.analysis_image_mode == "composite":
            image_layout = (
                "The image is a side-by-side pair: LEFT is the original observation and "
                "RIGHT is a globally visibility-normalized diagnostic view. Judge blur "
                "and noise mainly from the right half, but do not treat its brightness as "
                "the true exposure."
            )
        elif self.analysis_image_mode == "enhanced":
            image_layout = (
                "The image is a globally visibility-normalized diagnostic view of the "
                "original low-light observation. The transform is global and monotonic. "
                "Use it only to inspect blur, noise, and spatial illumination variation; "
                "do not infer the original exposure from its displayed brightness."
            )
        else:
            image_layout = "The provided image is the original low-light observation."

        return f"""
You are analyzing one low-light, potentially motion-blurred image.
{image_layout}

Your task is intentionally limited to THREE independent visual judgments.
Do not estimate overall brightness, shadow clipping, highlight risk, whether PCE
should run, or any PCE numerical parameter. Those quantities are measured and
controlled by deterministic code.

1. motion blur severity: choose exactly one of
   "none", "mild", "moderate", "severe", "uncertain".
   Motion blur means directional trails, duplicated edges, elongated contours,
   or spatially spread boundaries. Do not confuse darkness with blur.

2. visible noise severity: choose exactly one of
   "none", "mild", "moderate", "severe", "uncertain".
   Noise means random grain, chromatic speckles, or irregular pixel fluctuations.
   Do not label smooth dark regions as noisy without visible evidence.

3. illumination spatial distribution: choose exactly one of
   "uniform", "slightly_nonuniform", "strongly_nonuniform", "uncertain".
   This describes spatial exposure variation across regions, not global darkness.

Judge the three properties independently. If evidence is hidden by darkness,
return "uncertain" rather than "none". Give a concrete short evidence sentence
for each decision.

Return exactly one JSON object with these keys and no other text:
- "blur_level"
- "noise_level"
- "illumination_distribution"
- "blur_evidence"
- "noise_evidence"
- "illumination_evidence"

Use the exact key and category spellings shown above. Do not escape underscores:
write "blur_level", never "blur\\_level"; write "slightly_nonuniform",
never "slightly\\_nonuniform".
Do not output Markdown. Do not output numerical degradation scores or PCE parameters.
{retry}
""".strip()

    def _prepare_images(self, pil_image: Image.Image, device: torch.device):
        process_images = self._imports["process_images"]
        images = process_images([pil_image], self.image_processor, self.model.config)
        if images is None:
            raise RuntimeError("LLaVA process_images returned None")
        dtype = self._image_dtype(device)
        if isinstance(images, list):
            prepared = []
            for index, item in enumerate(images):
                if item is None:
                    raise RuntimeError(f"process_images returned None at index {index}")
                prepared.append(item.to(device=device, dtype=dtype, non_blocking=True))
            return prepared
        return images.to(device=device, dtype=dtype, non_blocking=True)

    def _generate(
        self,
        pil_image: Image.Image,
        question: str,
        temperature_override: Optional[float] = None,
    ) -> str:
        self.load()
        device = self._model_input_device()
        conv_templates = self._imports["conv_templates"]
        if self.conv_mode not in conv_templates:
            raise KeyError(f"Conversation template {self.conv_mode!r} is unavailable")

        image_token = self._imports["DEFAULT_IMAGE_TOKEN"]
        if bool(getattr(self.model.config, "mm_use_im_start_end", False)):
            image_token = (
                self._imports["DEFAULT_IM_START_TOKEN"]
                + image_token
                + self._imports["DEFAULT_IM_END_TOKEN"]
            )

        conversation = conv_templates[self.conv_mode].copy()
        conversation.append_message(conversation.roles[0], image_token + "\n" + question)
        conversation.append_message(conversation.roles[1], None)
        prompt = conversation.get_prompt()

        input_ids = self._imports["tokenizer_image_token"](
            prompt,
            self.tokenizer,
            self._imports["IMAGE_TOKEN_INDEX"],
            return_tensors="pt",
        )
        if input_ids is None:
            raise RuntimeError("tokenizer_image_token returned None")
        input_ids = input_ids.unsqueeze(0).to(device)
        image_tensor = self._prepare_images(pil_image, device)

        temperature = self.temperature if temperature_override is None else float(temperature_override)
        generate_kwargs: Dict[str, Any] = {
            "images": image_tensor,
            "image_sizes": [pil_image.size],
            "do_sample": temperature > 0.0,
            "num_beams": self.num_beams,
            "max_new_tokens": self.max_new_tokens,
            "use_cache": True,
        }
        if temperature > 0.0:
            generate_kwargs["temperature"] = temperature
            generate_kwargs["top_p"] = self.top_p
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_id is not None:
            generate_kwargs["pad_token_id"] = eos_id

        with torch.inference_mode():
            
            
            output_ids = self.model.generate(input_ids, **generate_kwargs)

        if output_ids is None or output_ids.ndim != 2:
            raise RuntimeError("LLaVA generate returned an invalid token tensor")

        
        if (
            output_ids.shape[1] >= input_ids.shape[1]
            and torch.equal(output_ids[:, : input_ids.shape[1]], input_ids)
        ):
            generated_ids = output_ids[:, input_ids.shape[1] :]
        else:
            generated_ids = output_ids

        text = self.tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()
        if not text:
            raise LLaVAOutputError("LLaVA returned an empty response")
        return text

    @staticmethod
    def _repair_llava_json_text(text: str) -> str:
        
        return str(text).replace("\\_", "_")

    @staticmethod
    def _canonical_json_key(key: Any) -> str:
        
        text = str(key).strip().lower()
        text = text.replace("\\_", "_")
        text = text.replace("-", "_")
        text = re.sub(r"\s+", "_", text)
        text = re.sub(r"_+", "_", text)
        return text.strip("_")

    @classmethod
    def _normalize_llava_payload(
        cls,
        payload: Mapping[str, Any],
    ) -> Dict[str, Any]:
        
        normalized: Dict[str, Any] = {}
        for key, value in payload.items():
            normalized[cls._canonical_json_key(key)] = value

        aliases = {
            "blur": "blur_level",
            "blur_severity": "blur_level",
            "motion_blur": "blur_level",
            "motion_blur_level": "blur_level",
            "motion_blur_severity": "blur_level",
            "noise": "noise_level",
            "noise_severity": "noise_level",
            "visible_noise": "noise_level",
            "visible_noise_level": "noise_level",
            "illumination": "illumination_distribution",
            "illumination_level": "illumination_distribution",
            "illumination_pattern": "illumination_distribution",
            "illumination_nonuniformity": "illumination_distribution",
            "illumination_non_uniformity": "illumination_distribution",
            "blur_reason": "blur_evidence",
            "motion_blur_evidence": "blur_evidence",
            "noise_reason": "noise_evidence",
            "visible_noise_evidence": "noise_evidence",
            "illumination_reason": "illumination_evidence",
            "illumination_distribution_evidence": "illumination_evidence",
        }
        for source_key, target_key in aliases.items():
            if target_key not in normalized and source_key in normalized:
                normalized[target_key] = normalized[source_key]

        
        
        for field_name in (
            "blur_level",
            "noise_level",
            "illumination_distribution",
        ):
            value = normalized.get(field_name)
            if isinstance(value, str):
                value = value.strip().lower()
                value = value.replace("\\_", "_")
                value = value.replace("-", "_")
                value = re.sub(r"\s+", "_", value)
                value = re.sub(r"_+", "_", value)
                normalized[field_name] = value.strip("_")

        return normalized

    @classmethod
    def _extract_json(cls, text: str) -> Dict[str, Any]:
        cleaned = str(text).strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cls._repair_llava_json_text(cleaned)

        for loader in (json.loads, ast.literal_eval):
            try:
                value = loader(cleaned)
                if isinstance(value, dict):
                    return cls._normalize_llava_payload(value)
            except (json.JSONDecodeError, ValueError, SyntaxError):
                pass

        start = cleaned.find("{")
        if start < 0:
            raise LLaVAOutputError("LLaVA response contains no JSON object")

        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(cleaned)):
            char = cleaned[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    object_text = cls._repair_llava_json_text(
                        cleaned[start : index + 1]
                    )
                    try:
                        value = json.loads(object_text)
                    except json.JSONDecodeError as exc:
                        try:
                            value = ast.literal_eval(object_text)
                        except (ValueError, SyntaxError) as literal_exc:
                            raise LLaVAOutputError(
                                f"Invalid JSON object: {exc}"
                            ) from literal_exc
                    if not isinstance(value, dict):
                        raise LLaVAOutputError("Parsed JSON is not an object")
                    return cls._normalize_llava_payload(value)
        raise LLaVAOutputError("LLaVA JSON object is incomplete")

    @staticmethod
    def _canonical_level(value: Any, kind: str) -> str:
        text = str(value).strip().lower()
        text = text.replace("\\_", "_").replace("-", "_").replace(" ", "_")
        text = re.sub(r"_+", "_", text).strip("_")
        common_aliases = {
            "absent": "none",
            "no": "none",
            "low": "mild",
            "medium": "moderate",
            "high": "severe",
            "unknown": "uncertain",
            "cannot_tell": "uncertain",
            "not_sure": "uncertain",
        }
        text = common_aliases.get(text, text)

        if kind in {"blur", "noise"}:
            allowed = {"none", "mild", "moderate", "severe", "uncertain"}
        else:
            illumination_aliases = {
                "slight_nonuniform": "slightly_nonuniform",
                "slightly_non_uniform": "slightly_nonuniform",
                "nonuniform": "slightly_nonuniform",
                "non_uniform": "slightly_nonuniform",
                "moderately_nonuniform": "slightly_nonuniform",
                "strong_nonuniform": "strongly_nonuniform",
                "strongly_non_uniform": "strongly_nonuniform",
                "severe": "strongly_nonuniform",
                "moderate": "slightly_nonuniform",
                "mild": "slightly_nonuniform",
                "none": "uniform",
            }
            text = illumination_aliases.get(text, text)
            allowed = {
                "uniform",
                "slightly_nonuniform",
                "strongly_nonuniform",
                "uncertain",
            }

        if text not in allowed:
            raise LLaVAOutputError(f"Unsupported {kind} level: {value!r}")
        return text

    @staticmethod
    def _validate_evidence(value: Any, field_name: str) -> str:
        text = re.sub(r"\s+", " ", str(value).strip())
        placeholders = {"", "none", "n/a", "unknown", "evidence", "reason"}
        if text.lower() in placeholders or len(text) < 8:
            raise LLaVAOutputError(f"{field_name} is missing or too vague")
        return text

    def _parse_visual_assessment(
        self,
        image_name: str,
        raw_response: str,
        stats: Dict[str, float],
        photometric: Dict[str, float],
    ) -> DegradationAssessment:
        
        
        payload = self._extract_json(raw_response)

        required = {
            "blur_level",
            "noise_level",
            "illumination_distribution",
            "blur_evidence",
            "noise_evidence",
            "illumination_evidence",
        }
        missing = sorted(required.difference(payload.keys()))
        if missing:
            raise LLaVAOutputError(f"LLaVA JSON is missing keys: {missing}")

        blur_level = self._canonical_level(payload["blur_level"], "blur")
        noise_level = self._canonical_level(payload["noise_level"], "noise")
        illumination_level = self._canonical_level(
            payload["illumination_distribution"], "illumination"
        )
        blur_evidence = self._validate_evidence(payload["blur_evidence"], "blur_evidence")
        noise_evidence = self._validate_evidence(payload["noise_evidence"], "noise_evidence")
        illumination_evidence = self._validate_evidence(
            payload["illumination_evidence"], "illumination_evidence"
        )

        
        if (
            blur_level == "uncertain"
            and noise_level == "uncertain"
            and illumination_level == "uncertain"
        ):
            raise LLaVAOutputError("All three LLaVA visual judgments are uncertain")

        reason = (
            f"blur={blur_level}: {blur_evidence}; "
            f"noise={noise_level}: {noise_evidence}; "
            f"illumination={illumination_level}: {illumination_evidence}"
        )
        apply = self._should_apply(stats)

        return DegradationAssessment(
            image_name=image_name,
            low_light_score=photometric["low_light_score"],
            blur_score=self._BLUR_LEVEL_TO_SCORE[blur_level],
            noise_score=self._NOISE_LEVEL_TO_SCORE[noise_level],
            highlight_risk=photometric["highlight_risk"],
            illumination_nonuniformity=self._ILLUM_LEVEL_TO_SCORE[illumination_level],
            shadow_clipping=photometric["shadow_clipping"],
            llava_apply_pce=apply,
            
            llava_indicator=self.baseline_indicator,
            llava_outer_iters=self.baseline_outer,
            llava_inner_iters=list(self.baseline_inner),
            reason=reason,
            raw_response=raw_response,
            image_statistics=stats,
            parse_ok=True,
            error=None,
            blur_level=blur_level,
            noise_level=noise_level,
            illumination_level=illumination_level,
            blur_evidence=blur_evidence,
            noise_evidence=noise_evidence,
            illumination_evidence=illumination_evidence,
        )

    
    
    

    def _should_apply(self, stats: Mapping[str, float]) -> bool:
        if self.always_apply_pce:
            return True
        mean = float(stats.get("mean_luminance", 0.0))
        dark_ratio = float(stats.get("dark_ratio_010", stats.get("dark_ratio", 0.0)))
        return not (mean > self.skip_mean_above and dark_ratio < self.skip_dark_ratio_below)

    @staticmethod
    def _level_factor(level: str, kind: str) -> Optional[float]:
        if level == "uncertain":
            return None
        if kind in {"blur", "noise"}:
            return {
                "none": 0.0,
                "mild": 1.0 / 3.0,
                "moderate": 2.0 / 3.0,
                "severe": 1.0,
            }[level]
        return {
            "uniform": 0.0,
            "slightly_nonuniform": 0.5,
            "strongly_nonuniform": 1.0,
        }[level]

    def _statistics_indicator(
        self,
        assessment: DegradationAssessment,
    ) -> Tuple[float, Dict[str, float]]:
        low = assessment.low_light_score / 100.0
        clipping = assessment.shadow_clipping / 100.0
        highlight = assessment.highlight_risk / 100.0
        mean = float(assessment.image_statistics.get("mean_luminance", 0.0))

        severity = _clamp(0.70 * low + 0.30 * clipping, 0.0, 1.0)
        photo_delta = _clamp(
            self.photometric_gain * (severity - self.photometric_center),
            self.photo_delta_min,
            self.photo_delta_max,
        )
        clipping_bonus = self.clipping_bonus_max * _clamp(
            (clipping - 0.65) / 0.35, 0.0, 1.0
        )
        dark_bonus = self.extreme_dark_bonus if mean < 0.05 else 0.0
        measured_highlight_penalty = self.highlight_penalty * highlight

        indicator = (
            self.baseline_indicator
            + photo_delta
            + clipping_bonus
            + dark_bonus
            - measured_highlight_penalty
        )
        components = {
            "severity": severity,
            "photo_delta": photo_delta,
            "clipping_bonus": clipping_bonus,
            "extreme_dark_bonus": dark_bonus,
            "highlight_penalty": measured_highlight_penalty,
        }
        return indicator, components

    def _stable_parameters(self, assessment: DegradationAssessment) -> PCEParameters:
        if not self._should_apply(assessment.image_statistics):
            return PCEParameters(False, 0.0, 0, [], source="stable_no_pce")

        
        if not assessment.parse_ok and self.fallback_mode == "fixed_baseline":
            return PCEParameters(
                True,
                self.baseline_indicator,
                self.baseline_outer,
                list(self.baseline_inner),
                source="fixed_baseline_fallback",
            )

        indicator, _ = self._statistics_indicator(assessment)

        
        
        if assessment.parse_ok:
            blur_factor = self._level_factor(assessment.blur_level, "blur")
            noise_factor = self._level_factor(assessment.noise_level, "noise")
            illum_factor = self._level_factor(assessment.illumination_level, "illumination")
            if blur_factor is not None:
                indicator -= self.blur_penalty * blur_factor
            if noise_factor is not None:
                indicator -= self.noise_penalty * noise_factor
            if illum_factor is not None:
                indicator -= self.nonuniform_penalty * illum_factor
            source = "statistics_llava_indicator_only"
        else:
            source = "statistics_only_fallback"

        indicator = _clamp(
            indicator,
            self.stable_min_indicator,
            self.stable_max_indicator,
        )
        return PCEParameters(
            True,
            float(indicator),
            self.baseline_outer,
            list(self.baseline_inner),
            source=source,
        )

    def choose_parameters(self, assessment: DegradationAssessment) -> PCEParameters:
        
        return self._stable_parameters(assessment)

    def _fallback_assessment(
        self,
        image_name: str,
        stats: Dict[str, float],
        photometric: Dict[str, float],
        error: Exception,
        raw_response: str = "",
    ) -> DegradationAssessment:
        return DegradationAssessment(
            image_name=image_name,
            low_light_score=photometric["low_light_score"],
            blur_score=50.0,
            noise_score=50.0,
            highlight_risk=photometric["highlight_risk"],
            illumination_nonuniformity=50.0,
            shadow_clipping=photometric["shadow_clipping"],
            llava_apply_pce=self._should_apply(stats),
            llava_indicator=self.baseline_indicator,
            llava_outer_iters=self.baseline_outer,
            llava_inner_iters=list(self.baseline_inner),
            reason=(
                "LLaVA visual assessment was unavailable; the verified fixed PCE "
                "baseline is used without interpreting uncertain visual levels."
            ),
            raw_response=raw_response,
            image_statistics=stats,
            parse_ok=False,
            error=f"{type(error).__name__}: {error}",
            blur_level="uncertain",
            noise_level="uncertain",
            illumination_level="uncertain",
            blur_evidence="LLaVA assessment unavailable.",
            noise_evidence="LLaVA assessment unavailable.",
            illumination_evidence="LLaVA assessment unavailable.",
        )

    
    
    

    def assess(self, image: torch.Tensor, image_name: str) -> DegradationAssessment:
        normalized = _normalize_input_tensor(image)
        stats = compute_image_statistics(normalized)
        photometric = compute_photometric_scores(stats)

        
        
        if not self.enabled:
            disabled_error = RuntimeError("LLaVA-PCE is disabled")
            assessment = self._fallback_assessment(
                image_name, stats, photometric, disabled_error
            )
            assessment.parameters = PCEParameters(
                self._should_apply(stats),
                self.baseline_indicator if self._should_apply(stats) else 0.0,
                self.baseline_outer if self._should_apply(stats) else 0,
                list(self.baseline_inner) if self._should_apply(stats) else [],
                source="fixed_baseline_disabled",
            )
            return assessment

        pil_image = build_llava_analysis_image(
            normalized,
            mode=self.analysis_image_mode,
            target_mean=self.diagnostic_target_mean,
            max_gain=self.diagnostic_max_gain,
            gamma=self.diagnostic_gamma,
        )

        raw_response = ""
        retry_feedback: Optional[str] = None
        output_errors: List[str] = []
        last_output_exception: Optional[Exception] = None

        for attempt in range(self.max_assessment_attempts):
            try:
                question = self._build_question(retry_feedback)
                retry_temperature = (
                    None
                    if attempt == 0
                    else max(self.temperature, self.retry_temperature)
                )
                raw_response = self._generate(
                    pil_image,
                    question,
                    temperature_override=retry_temperature,
                )
                assessment = self._parse_visual_assessment(
                    image_name,
                    raw_response,
                    stats,
                    photometric,
                )
                assessment.parameters = self.choose_parameters(assessment)
                return assessment
            except LLaVAOutputError as exc:
                last_output_exception = exc
                message = f"attempt {attempt + 1}: {type(exc).__name__}: {exc}"
                output_errors.append(message)
                retry_feedback = message
            except Exception as exc:
                
                
                if self.fail_on_error:
                    raise
                fallback = self._fallback_assessment(
                    image_name, stats, photometric, exc, raw_response
                )
                fallback.parameters = self.choose_parameters(fallback)
                return fallback

        final_error = RuntimeError("; ".join(output_errors))
        fallback = self._fallback_assessment(
            image_name,
            stats,
            photometric,
            final_error,
            raw_response,
        )
        fallback.parameters = self.choose_parameters(fallback)
        return fallback