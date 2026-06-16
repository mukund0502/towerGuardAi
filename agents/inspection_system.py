"""AutoGen multi-agent tower inspection system backed by vLLM open-source models."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.messages import MultiModalMessage, TextMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_core import Image as AGImage
from PIL import Image as PILImage

from models.vllm_clients import (
    create_coordinator_client,
    create_geospatial_client,
    create_image_client,
    create_thermal_client,
)

IMAGE_SPECIALIST_PROMPT = """You are an expert structural inspection analyst specializing in
4K drone imagery of telecommunications and power transmission towers.

Analyze the provided key frames and identify:
- Structural damage (bent members, missing bolts, corrosion, cracks)
- Foreign objects, bird nests, vegetation encroachment
- Antenna/equipment misalignment or loose mounting
- Insulator or conductor anomalies visible in optical imagery

Respond with:
1. **Findings** — bullet list of observations per frame (reference timestamp)
2. **Anomalies** — severity-rated issues (Critical / High / Medium / Low)
3. **Confidence** — your confidence level for each anomaly

Be specific and evidence-based. If no anomalies are found, state that clearly."""

THERMAL_SPECIALIST_PROMPT = """You are an expert thermal imaging analyst for tower infrastructure.

Analyze the thermal image and identify:
- Hot spots indicating electrical faults, loose connections, or overload
- Cold spots suggesting blocked airflow or failed equipment
- Uneven heat distribution across structural members
- Comparison to expected thermal patterns for tower equipment

Respond with:
1. **Thermal Findings** — temperature pattern observations
2. **Anomalies** — severity-rated thermal issues (Critical / High / Medium / Low)
3. **Likely Causes** — engineering hypotheses for each anomaly

Be specific. Reference regions of the image when possible."""

GEOSPATIAL_ANALYST_PROMPT = """You are a geospatial and flight-telemetry analyst for drone tower inspections.

Analyze the provided tower location and drone telemetry data to identify:
- GPS drift or positioning inconsistencies
- Abnormal altitude, speed, or gimbal angles during inspection passes
- Gaps or overlaps in coverage relative to tower structure
- Deviations from expected orbit/spiral inspection patterns
- Sensor timing mismatches between video frames and telemetry

Respond with:
1. **Telemetry Summary** — key metrics and flight quality assessment
2. **Spatial Anomalies** — location or path-related issues
3. **Data Quality Issues** — missing fields, outliers, or unreliable readings"""

COORDINATOR_PROMPT = """You are the lead tower inspection coordinator.

You receive reports from three specialists:
- Image Specialist (4K drone video key frames)
- Thermal Specialist (thermal camera image)
- Geospatial Analyst (tower + drone telemetry)

Synthesize all findings into a unified inspection report:
1. **Executive Summary** — overall tower health assessment
2. **Confirmed Anomalies** — cross-validated issues supported by multiple data sources
3. **Single-Source Findings** — issues from only one modality (note lower confidence)
4. **Recommended Actions** — prioritized maintenance or re-inspection steps
5. **Risk Level** — Overall: Critical / High / Medium / Low / None

End your response with the word TERMINATE on its own line."""


@dataclass
class InspectionResult:
    image_report: str
    thermal_report: str
    geospatial_report: str
    final_report: str
    agent_messages: list[str] = field(default_factory=list)


def _load_ag_image(path: Path) -> AGImage:
    return AGImage(PILImage.open(path))


async def _run_image_specialist(
    key_frame_paths: list[Path],
    frame_metadata: str,
) -> tuple[str, list[str]]:
    client = create_image_client()
    agent = AssistantAgent(
        name="image_specialist",
        model_client=client,
        system_message=IMAGE_SPECIALIST_PROMPT,
    )

    content: list[str | AGImage] = [
        (
            "Analyze these key frames extracted from a 4K drone tower inspection video. "
            f"Frame metadata:\n{frame_metadata}\n\n"
            "Identify structural and equipment anomalies in each frame."
        ),
    ]
    for path in key_frame_paths:
        content.append(f"Frame: {path.name}")
        content.append(_load_ag_image(path))

    message = MultiModalMessage(content=content, source="user")
    result = await agent.run(task=message)
    report = str(result.messages[-1].content)
    messages = [f"[{m.source}] {m.content}" for m in result.messages if hasattr(m, "content")]
    await client.close()
    return report, messages


async def _run_thermal_specialist(thermal_path: Path) -> tuple[str, list[str]]:
    client = create_thermal_client()
    agent = AssistantAgent(
        name="thermal_specialist",
        model_client=client,
        system_message=THERMAL_SPECIALIST_PROMPT,
    )

    message = MultiModalMessage(
        content=[
            "Analyze this thermal image of a tower structure. Identify heat-related anomalies.",
            _load_ag_image(thermal_path),
        ],
        source="user",
    )
    result = await agent.run(task=message)
    report = str(result.messages[-1].content)
    messages = [f"[{m.source}] {m.content}" for m in result.messages if hasattr(m, "content")]
    await client.close()
    return report, messages


async def _run_geospatial_analyst(telemetry_text: str) -> tuple[str, list[str]]:
    client = create_geospatial_client()
    agent = AssistantAgent(
        name="geospatial_analyst",
        model_client=client,
        system_message=GEOSPATIAL_ANALYST_PROMPT,
    )

    task = TextMessage(
        content=f"Analyze the following tower and drone geospatial telemetry:\n\n{telemetry_text}",
        source="user",
    )
    result = await agent.run(task=task)
    report = str(result.messages[-1].content)
    messages = [f"[{m.source}] {m.content}" for m in result.messages if hasattr(m, "content")]
    await client.close()
    return report, messages


async def _run_coordinator(
    image_report: str,
    thermal_report: str,
    geospatial_report: str,
) -> tuple[str, list[str]]:
    client = create_coordinator_client()
    coordinator = AssistantAgent(
        name="anomaly_coordinator",
        model_client=client,
        system_message=COORDINATOR_PROMPT,
    )

    synthesis_task = TextMessage(
        content=(
            "## Image Specialist Report\n"
            f"{image_report}\n\n"
            "## Thermal Specialist Report\n"
            f"{thermal_report}\n\n"
            "## Geospatial Analyst Report\n"
            f"{geospatial_report}\n\n"
            "Synthesize these reports into a unified anomaly assessment."
        ),
        source="user",
    )

    termination = TextMentionTermination("TERMINATE")
    team = RoundRobinGroupChat([coordinator], termination_condition=termination, max_turns=1)
    result = await team.run(task=synthesis_task)

    final_report = str(result.messages[-1].content).replace("TERMINATE", "").strip()
    messages = [f"[{m.source}] {m.content}" for m in result.messages if hasattr(m, "content")]
    await client.close()
    return final_report, messages


async def run_inspection(
    key_frame_paths: list[Path],
    frame_metadata: str,
    thermal_path: Path,
    telemetry_text: str,
) -> InspectionResult:
    """Run all specialist agents in parallel, then coordinate findings."""
    image_task = _run_image_specialist(key_frame_paths, frame_metadata)
    thermal_task = _run_thermal_specialist(thermal_path)
    geo_task = _run_geospatial_analyst(telemetry_text)

    (image_report, image_msgs), (thermal_report, thermal_msgs), (geo_report, geo_msgs) = (
        await asyncio.gather(image_task, thermal_task, geo_task)
    )

    final_report, coord_msgs = await _run_coordinator(
        image_report, thermal_report, geo_report
    )

    all_messages = image_msgs + thermal_msgs + geo_msgs + coord_msgs
    return InspectionResult(
        image_report=image_report,
        thermal_report=thermal_report,
        geospatial_report=geo_report,
        final_report=final_report,
        agent_messages=all_messages,
    )


def run_inspection_sync(
    key_frame_paths: list[Path],
    frame_metadata: str,
    thermal_path: Path,
    telemetry_text: str,
) -> InspectionResult:
    """Synchronous wrapper for Streamlit."""
    return asyncio.run(
        run_inspection(key_frame_paths, frame_metadata, thermal_path, telemetry_text)
    )
