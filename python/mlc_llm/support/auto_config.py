"""Help function for detecting the model configuration file `config.json`"""

import json
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from . import logging
from .style import bold, green

if TYPE_CHECKING:
    from mlc_llm.model import Model
    from mlc_llm.quantization import Quantization


logger = logging.getLogger(__name__)

FOUND = green("Found")


def detect_mlc_chat_config(mlc_chat_config: str) -> Path:
    """Detect and return the path that points to mlc-chat-config.json.
    If `mlc_chat_config` is a directory, it looks for mlc-chat-config.json below it.

    Parameters
    ---------
    mlc_chat_config : str
        The path to `mlc-chat-config.json`, or the directory containing
        `mlc-chat-config.json`.

    Returns
    -------
    mlc_chat_config_json_path : pathlib.Path
        The path points to mlc_chat_config.json.
    """
    from mlc_llm.model import MODEL_PRESETS

    from .download_cache import download_and_cache_mlc_weights

    if mlc_chat_config.startswith("HF://") or mlc_chat_config.startswith("http"):
        mlc_chat_config_path = Path(download_and_cache_mlc_weights(model_url=mlc_chat_config))
    elif isinstance(mlc_chat_config, str) and mlc_chat_config in MODEL_PRESETS:
        logger.info("%s mlc preset model: %s", FOUND, mlc_chat_config)
        content = MODEL_PRESETS[mlc_chat_config].copy()
        content["model_preset_tag"] = mlc_chat_config
        temp_file = tempfile.NamedTemporaryFile(
            suffix=".json",
            delete=False,
        )
        logger.info("Dumping config to: %s", temp_file.name)
        mlc_chat_config_path = Path(temp_file.name)
        with mlc_chat_config_path.open("w", encoding="utf-8") as mlc_chat_config_file:
            json.dump(content, mlc_chat_config_file, indent=2)
    else:
        mlc_chat_config_path = Path(mlc_chat_config)
    if not mlc_chat_config_path.exists():
        raise ValueError(f"{mlc_chat_config_path} does not exist.")

    if mlc_chat_config_path.is_dir():
        # search mlc-chat-config.json under path
        mlc_chat_config_json_path = mlc_chat_config_path / "mlc-chat-config.json"
        if not mlc_chat_config_json_path.exists():
            raise ValueError(f"Fail to find mlc-chat-config.json under {mlc_chat_config_path}.")
    else:
        mlc_chat_config_json_path = mlc_chat_config_path

    logger.info("%s model configuration: %s", FOUND, mlc_chat_config_json_path)
    return mlc_chat_config_json_path


def detect_config(config: str) -> Path:
    """Detect and return the path that points to config.json. If `config` is a directory,
    it looks for config.json below it.

    Parameters
    ---------
    config : str
        The preset name of the model, or the path to `config.json`, or the directory containing
        `config.json`.

    Returns
    -------
    config_json_path : pathlib.Path
        The path points to config.json.
    """
    from mlc_llm.model import MODEL_PRESETS

    if isinstance(config, str) and config in MODEL_PRESETS:
        logger.info("%s preset model: %s", FOUND, config)
        content = MODEL_PRESETS[config].copy()
        content["model_preset_tag"] = config
        temp_file = tempfile.NamedTemporaryFile(
            suffix=".json",
            delete=False,
        )
        logger.info("Dumping config to: %s", temp_file.name)
        config_path = Path(temp_file.name)
        with config_path.open("w", encoding="utf-8") as config_file:
            json.dump(content, config_file, indent=2)
    else:
        config_path = Path(config)
    if not config_path.exists():
        raise ValueError(f"{config_path} does not exist.")

    if config_path.is_dir():
        # search config.json under config path
        config_json_path = config_path / "config.json"
        if not config_json_path.exists():
            raise ValueError(f"Fail to find config.json under {config_path}.")
    else:
        config_json_path = config_path

    logger.info("%s model configuration: %s", FOUND, config_json_path)
    return config_json_path


def detect_model_type(model_type: str, config: Path) -> "Model":
    """Detect the model type from the configuration file. If `model_type` is "auto", it will be
    inferred from the configuration file. Otherwise, it will be used as the model type, and sanity
    check will be performed.

    Parameters
    ----------
    model_type : str
        The model type, for example, "llama".

    config : pathlib.Path
        The path to config.json.

    Returns
    -------
    model : mlc_llm.compiler.Model
        The model type.
    """

    from mlc_llm.model import MODELS

    autodetected = model_type == "auto"
    if autodetected:
        with open(config, encoding="utf-8") as config_file:
            cfg = json.load(config_file)
        if "model_type" not in cfg and (
            "model_config" not in cfg or "model_type" not in cfg["model_config"]
        ):
            raise ValueError(
                f"'model_type' not found in: {config}. "
                f"Please explicitly specify `--model-type` instead."
            )
        model_type = cfg["model_type"] if "model_type" in cfg else cfg["model_config"]["model_type"]
    if model_type in ["mixformer-sequential"]:
        model_type = "phi-msft"
    logger.info("%s model type: %s. Use `--model-type` to override.", FOUND, bold(model_type))
    if model_type not in MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Available ones: {list(MODELS.keys())}")
    if autodetected:
        _warn_if_vision_dropped(model_type, config)
    return MODELS[model_type]


#: Model types a VL `config.json` names for itself, mapped to the type that actually
#: keeps the vision tower. Only consulted when the type was auto-detected.
_VISION_VARIANT = {
    "qwen3_5": "qwen3_5_vl",
    "qwen3_5_moe": "qwen3_5_moe_vl",
}


def _warn_if_vision_dropped(model_type: str, config: Path) -> None:
    """Say something when auto-detection is about to silently discard a vision tower.

    Qwen3.5/3.6 VL checkpoints declare `"model_type": "qwen3_5"` / `"qwen3_5_moe"` in
    their own `config.json` even though they carry a `vision_config` — the multimodal
    variant has no distinct name upstream. `--model-type auto` therefore resolves to the
    text-only model and drops every `model.visual.*` tensor, with no error: the loader
    simply never asks for them, and you get a model that reads text and cannot see.

    That is not hypothetical. It is how the 35B was first compiled here, dropping 333
    tensors, and it went unnoticed until the tower was gated. Warn rather than override,
    because text-only is a legitimate thing to want from a VL checkpoint (it is what
    `qwen3_5_moe_text` exists for) — but it should be a choice, not a default nobody saw.
    Only reached when the type was auto-detected: someone who passed `--model-type` has
    already chosen, and does not need telling.
    """
    vision_type = _VISION_VARIANT.get(model_type)
    if vision_type is None:
        return
    try:
        with open(config, encoding="utf-8") as config_file:
            cfg = json.load(config_file)
    except (OSError, json.JSONDecodeError):  # pragma: no cover - warning path only
        return
    if not cfg.get("vision_config") and not cfg.get("model_config", {}).get("vision_config"):
        return
    logger.warning(
        "This checkpoint carries a %s, but its config.json names the text-only model type %s, "
        "so every `model.visual.*` tensor will be DROPPED and the compiled model will not see "
        "images. Pass `--model-type %s` to keep the vision tower, or %s to choose text-only "
        "deliberately.",
        bold("vision_config"),
        bold(model_type),
        bold(vision_type),
        bold(model_type + "_text"),
    )


def detect_quantization(quantization_arg: str, config: Path) -> "Quantization":
    """Detect the model quantization scheme from the configuration file or `--quantization`
    argument. If `--quantization` is provided, it will override the value on the configuration
    file.

    Parameters
    ----------
    quantization_arg : str
        The quantization scheme, for example, "q4f16_1".

    config : pathlib.Path
        The path to mlc-chat-config.json.

    Returns
    -------
    quantization : mlc_llm.quantization.Quantization
        The model quantization scheme.
    """
    from mlc_llm.quantization import (
        QUANTIZATION,
    )

    with open(config, encoding="utf-8") as config_file:
        cfg = json.load(config_file)
    if quantization_arg is not None:
        quantization = QUANTIZATION[quantization_arg]
    elif "quantization" in cfg:
        quantization = QUANTIZATION[cfg["quantization"]]
    else:
        raise ValueError(
            f"'quantization' not found in: {config}. "
            f"Please explicitly specify `--quantization` instead."
        )
    return quantization
