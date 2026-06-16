"""vLLM model clients for open-source vision and text models."""

from __future__ import annotations

from autogen_core.models import ModelFamily, ModelInfo
from autogen_ext.models.openai import OpenAIChatCompletionClient

import config


def _vision_model_info() -> ModelInfo:
    return ModelInfo(
        vision=True,
        function_calling=True,
        json_output=True,
        structured_output=True,
        family=ModelFamily.UNKNOWN,
    )


def _text_model_info() -> ModelInfo:
    return ModelInfo(
        vision=False,
        function_calling=True,
        json_output=True,
        structured_output=True,
        family=ModelFamily.UNKNOWN,
    )


def create_image_client() -> OpenAIChatCompletionClient:
    """Open-source vision model served by vLLM for drone tower frame analysis."""
    return OpenAIChatCompletionClient(
        model=config.VLLM_VISION_MODEL,
        base_url=config.VLLM_VISION_BASE_URL,
        api_key=config.VLLM_API_KEY,
        model_info=_vision_model_info(),
    )


def create_thermal_client() -> OpenAIChatCompletionClient:
    """Open-source vision model served by vLLM for thermal image analysis."""
    return OpenAIChatCompletionClient(
        model=config.VLLM_THERMAL_MODEL,
        base_url=config.VLLM_THERMAL_BASE_URL,
        api_key=config.VLLM_API_KEY,
        model_info=_vision_model_info(),
    )


def create_geospatial_client() -> OpenAIChatCompletionClient:
    """Open-source text model served by vLLM for telemetry reasoning."""
    return OpenAIChatCompletionClient(
        model=config.VLLM_TEXT_MODEL,
        base_url=config.VLLM_TEXT_BASE_URL,
        api_key=config.VLLM_API_KEY,
        model_info=_text_model_info(),
    )


def create_coordinator_client() -> OpenAIChatCompletionClient:
    """Open-source text model served by vLLM for cross-modal anomaly synthesis."""
    return OpenAIChatCompletionClient(
        model=config.VLLM_TEXT_MODEL,
        base_url=config.VLLM_TEXT_BASE_URL,
        api_key=config.VLLM_API_KEY,
        model_info=_text_model_info(),
    )
