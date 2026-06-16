"""TowerGuard AI — multi-modal tower inspection with AutoGen + vLLM open-source models."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import streamlit as st

import config
from agents.inspection_system import run_inspection_sync
from utils.frame_extractor import extract_key_frames
from utils.telemetry import parse_telemetry_file, telemetry_from_form

st.set_page_config(
    page_title="TowerGuard AI",
    page_icon="📡",
    layout="wide",
)

st.title("TowerGuard AI")
st.caption(
    "Multi-modal tower inspection using AutoGen agents with open-source models served by vLLM"
)

with st.sidebar:
    st.header("vLLM Model Endpoints")
    st.markdown(
        f"""
        **Vision model** (image + thermal specialists)  
        `{config.VLLM_VISION_MODEL}`  
        `{config.VLLM_VISION_BASE_URL}`

        **Text model** (geospatial + coordinator)  
        `{config.VLLM_TEXT_MODEL}`  
        `{config.VLLM_TEXT_BASE_URL}`
        """
    )
    st.info(
        "Start vLLM servers before running analysis. "
        "See `scripts/start_vllm_servers.ps1` for example commands."
    )
    max_frames = st.slider("Max key frames from video", 3, 12, config.MAX_KEY_FRAMES)

tab_video, tab_thermal, tab_telemetry = st.tabs(
    ["Drone Video (4K)", "Thermal Image", "Geospatial Telemetry"]
)

video_file = None
thermal_file = None
telemetry_text = ""

with tab_video:
    st.subheader("Upload 4K Drone Video")
    video_file = st.file_uploader(
        "Tower inspection video",
        type=["mp4", "avi", "mov", "mkv"],
        help="4K drone footage circling or inspecting the tower",
    )
    if video_file:
        st.video(video_file)

with tab_thermal:
    st.subheader("Upload Thermal Image")
    thermal_file = st.file_uploader(
        "Thermal capture of tower",
        type=["jpg", "jpeg", "png", "tiff", "tif"],
    )
    if thermal_file:
        st.image(thermal_file, caption="Thermal image", use_container_width=True)

with tab_telemetry:
    st.subheader("Geospatial Telemetry")
    telemetry_mode = st.radio(
        "Input method",
        ["Upload file (CSV / JSON / GeoJSON)", "Manual form"],
        horizontal=True,
    )

    if telemetry_mode == "Upload file (CSV / JSON / GeoJSON)":
        telemetry_upload = st.file_uploader(
            "Telemetry file",
            type=["csv", "json", "geojson"],
        )
        if telemetry_upload:
            telemetry_text = parse_telemetry_file(
                telemetry_upload.read(), telemetry_upload.name
            )
            st.text_area("Parsed telemetry preview", telemetry_text, height=250)
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            tower_lat = st.number_input("Tower latitude", value=37.7749, format="%.6f")
        with col2:
            tower_lon = st.number_input("Tower longitude", value=-122.4194, format="%.6f")
        with col3:
            tower_alt = st.number_input("Tower altitude (m)", value=120.0)

        st.markdown("**Drone flight points**")
        num_points = st.number_input("Number of flight records", 1, 20, 5)
        drone_records = []
        for i in range(int(num_points)):
            with st.expander(f"Flight point {i + 1}", expanded=i == 0):
                c1, c2, c3 = st.columns(3)
                with c1:
                    lat = st.number_input(
                        f"Lat #{i+1}", value=tower_lat + 0.0001 * i, key=f"lat_{i}"
                    )
                with c2:
                    lon = st.number_input(
                        f"Lon #{i+1}", value=tower_lon + 0.0001 * i, key=f"lon_{i}"
                    )
                with c3:
                    alt = st.number_input(f"Altitude m #{i+1}", value=80.0 + i * 5, key=f"alt_{i}")
                c4, c5, c6 = st.columns(3)
                with c4:
                    speed = st.number_input(f"Speed m/s #{i+1}", value=5.0, key=f"spd_{i}")
                with c5:
                    heading = st.number_input(f"Heading deg #{i+1}", value=90.0 * i, key=f"hdg_{i}")
                with c6:
                    gimbal = st.number_input(f"Gimbal pitch deg #{i+1}", value=-45.0, key=f"gim_{i}")
                drone_records.append(
                    {
                        "latitude": lat,
                        "longitude": lon,
                        "altitude_m": alt,
                        "speed_m_s": speed,
                        "heading_deg": heading,
                        "gimbal_pitch_deg": gimbal,
                    }
                )
        telemetry_text = telemetry_from_form(tower_lat, tower_lon, tower_alt, drone_records)

st.divider()

run_analysis = st.button("Run Multi-Agent Anomaly Detection", type="primary", use_container_width=True)

if run_analysis:
    if not video_file:
        st.error("Please upload a drone video.")
        st.stop()
    if not thermal_file:
        st.error("Please upload a thermal image.")
        st.stop()
    if not telemetry_text.strip():
        st.error("Please provide geospatial telemetry data.")
        st.stop()

    with st.status("Running inspection pipeline...", expanded=True) as status:
        work_dir = Path(tempfile.mkdtemp(dir=config.OUTPUT_DIR))

        st.write("Saving uploaded files...")
        video_path = work_dir / video_file.name
        video_path.write_bytes(video_file.getvalue())
        thermal_path = work_dir / thermal_file.name
        thermal_path.write_bytes(thermal_file.getvalue())

        st.write("Extracting unique key frames from 4K video...")
        frames_dir = work_dir / "keyframes"
        key_frames = extract_key_frames(video_path, frames_dir, max_frames=max_frames)

        frame_meta_lines = [
            f"- {kf.image_path.name}: frame #{kf.frame_index}, "
            f"t={kf.timestamp_sec}s, score={kf.score}"
            for kf in key_frames
        ]
        frame_metadata = "\n".join(frame_meta_lines)

        st.write(f"Selected {len(key_frames)} key frames.")
        cols = st.columns(min(len(key_frames), 4))
        for idx, kf in enumerate(key_frames):
            cols[idx % len(cols)].image(
                str(kf.image_path),
                caption=f"t={kf.timestamp_sec}s",
                use_container_width=True,
            )

        st.write("Running AutoGen specialists via vLLM (image, thermal, geospatial)...")
        try:
            result = run_inspection_sync(
                key_frame_paths=[kf.image_path for kf in key_frames],
                frame_metadata=frame_metadata,
                thermal_path=thermal_path,
                telemetry_text=telemetry_text,
            )
        except Exception as exc:
            status.update(label="Analysis failed", state="error")
            st.error(
                f"vLLM request failed: {exc}\n\n"
                "Ensure vLLM servers are running and endpoints in `.env` are correct."
            )
            st.stop()

        status.update(label="Analysis complete", state="complete")

    st.success("Inspection complete.")

    report_tab, detail_tab = st.tabs(["Unified Report", "Specialist Reports"])

    with report_tab:
        st.markdown("### Executive Anomaly Report")
        st.markdown(result.final_report)

        report_path = work_dir / "inspection_report.json"
        report_path.write_text(
            json.dumps(
                {
                    "final_report": result.final_report,
                    "image_report": result.image_report,
                    "thermal_report": result.thermal_report,
                    "geospatial_report": result.geospatial_report,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        st.download_button(
            "Download report (JSON)",
            data=report_path.read_text(encoding="utf-8"),
            file_name="tower_inspection_report.json",
            mime="application/json",
        )

    with detail_tab:
        st.markdown("#### Image Specialist (vLLM vision)")
        st.markdown(result.image_report)
        st.markdown("#### Thermal Specialist (vLLM vision)")
        st.markdown(result.thermal_report)
        st.markdown("#### Geospatial Analyst (vLLM text)")
        st.markdown(result.geospatial_report)
