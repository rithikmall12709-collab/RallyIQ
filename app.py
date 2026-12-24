from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import spearmanr

from rallyiq.court import COURT_LENGTH_M, COURT_WIDTH_M, CourtMapper
from rallyiq.pipeline import run_analysis

st.set_page_config(page_title="RallyIQ", page_icon="🎾", layout="wide")
st.title("🎾 RallyIQ")
st.caption("Tennis performance intelligence · computer-vision research MVP")

st.markdown(
    "Upload a match or practice video, calibrate the singles-court corners, and generate "
    "reviewable player/ball tracks and candidate tactical events. **When run locally, "
    "processing happens on your computer. When hosted, your video is uploaded to the "
    "hosting provider's server for processing and may be temporarily stored there.** "
    "Do not upload private footage or recordings of people who have not consented."
)

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_VIDEO_SECONDS = 45
TEMP_ROOT = Path(tempfile.gettempdir())
UPLOAD_ROOT = TEMP_ROOT / "rallyiq_uploads"
RESULT_ROOT = TEMP_ROOT / "rallyiq_results"


def delete_session_files(video_path: str, result_dir: str, result_state_key: str) -> None:
    """Delete the current session's upload and generated analysis files."""
    try:
        Path(video_path).unlink(missing_ok=True)
        shutil.rmtree(result_dir, ignore_errors=True)
        st.session_state.pop(result_state_key, None)
        st.session_state.pop("rallyiq_upload_video", None)
        st.session_state["rallyiq_deletion_complete"] = True
        st.session_state.pop("rallyiq_deletion_error", None)
    except OSError as exc:
        st.session_state["rallyiq_deletion_error"] = str(exc)


def cleanup_stale_files(directory: Path, max_age_seconds: int = 3600) -> None:
    """Remove RallyIQ temporary files older than one hour."""
    if not directory.exists():
        return
    cutoff = time.time() - max_age_seconds
    for path in directory.rglob("*"):
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
        except OSError:
            # A locked or concurrently used file is skipped and retried next run.
            continue
    # Remove empty directories from the deepest level upward.
    for path in sorted(directory.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        if path.is_dir():
            try:
                path.rmdir()
            except OSError:
                pass


cleanup_stale_files(UPLOAD_ROOT)
cleanup_stale_files(RESULT_ROOT)


def court_figure(events: pd.DataFrame, tracks: pd.DataFrame):
    fig = go.Figure()
    # Singles-court outline, service lines, center service line, and net.
    court_lines = [
        ([0, COURT_WIDTH_M], [0, 0]),
        ([0, COURT_WIDTH_M], [COURT_LENGTH_M, COURT_LENGTH_M]),
        ([0, 0], [0, COURT_LENGTH_M]),
        ([COURT_WIDTH_M, COURT_WIDTH_M], [0, COURT_LENGTH_M]),
        ([0, COURT_WIDTH_M], [6.40, 6.40]),
        ([0, COURT_WIDTH_M], [COURT_LENGTH_M - 6.40, COURT_LENGTH_M - 6.40]),
        ([COURT_WIDTH_M / 2, COURT_WIDTH_M / 2], [6.40, COURT_LENGTH_M - 6.40]),
        ([0, COURT_WIDTH_M], [COURT_LENGTH_M / 2, COURT_LENGTH_M / 2]),
    ]
    for x, y in court_lines:
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color="#202020", width=2), showlegend=False, hoverinfo="skip"))

    if not tracks.empty:
        player_rows = tracks[tracks.object_type == "player"]
        longest_player_ids = (
            player_rows.groupby("track_id").size().sort_values(ascending=False).head(2).index
            if not player_rows.empty else []
        )
        for index, track_id in enumerate(longest_player_ids, start=1):
            subset = player_rows[player_rows.track_id == track_id]
            fig.add_trace(
                go.Scatter(
                    x=subset.court_x,
                    y=subset.court_y,
                    mode="lines+markers",
                    name=f"Player track {index}",
                    marker=dict(size=5),
                    line=dict(width=2),
                    opacity=0.75,
                )
            )
        ball_rows = tracks[(tracks.object_type == "ball") & (tracks.track_id == "ball")]
        if not ball_rows.empty:
            ball_rows = ball_rows.dropna(subset=["court_x", "court_y"])
            fig.add_trace(
                go.Scatter(
                    x=ball_rows.court_x,
                    y=ball_rows.court_y,
                    mode="markers",
                    name="Ball detections",
                    marker=dict(size=4),
                    opacity=0.75,
                )
            )
    if not events.empty:
        valid = events.dropna(subset=["target_x", "target_y"])
        if not valid.empty:
            fig.add_trace(
                go.Scatter(
                    x=valid.target_x,
                    y=valid.target_y,
                    mode="markers",
                    name="Estimated shot targets",
                    marker=dict(size=10, symbol="x", color="#d62728"),
                    text=valid.event_id,
                    hovertemplate="%{text}<br>x=%{x:.1f} m, y=%{y:.1f} m<extra></extra>",
                )
            )
    fig.update_layout(
        height=650,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis=dict(range=[-0.5, COURT_WIDTH_M + 0.5], title="Court width (m)", scaleanchor="y", scaleratio=1),
        yaxis=dict(range=[-0.5, COURT_LENGTH_M + 0.5], title="Court length (m)"),
        legend=dict(orientation="h", y=1.02),
    )
    return fig


deletion_complete = st.session_state.pop("rallyiq_deletion_complete", False)
deletion_error = st.session_state.pop("rallyiq_deletion_error", None)
uploaded = st.file_uploader("Upload match footage", type=["mp4", "mov", "avi", "mkv", "m4v"], key="rallyiq_upload_video")
if deletion_complete:
    st.success("This session's video and analysis files were deleted.")
if deletion_error:
    st.error(f"Could not delete temporary files: {deletion_error}")
if uploaded is None:
    st.info("Start with a stable, elevated camera angle where both singles sidelines and baselines are visible.")
    st.markdown(
        "**Best first test:** a full-court practice recording, fixed camera, good lighting, "
        "and as few obstructions as possible. Start with a short clip (20–45 seconds)."
    )
    st.stop()

if uploaded.size > MAX_UPLOAD_BYTES:
    st.error("This demo is limited to 50 MB per video. Trim or compress the clip and try again.")
    st.stop()

raw = uploaded.getvalue()
file_hash = hashlib.sha1(raw).hexdigest()[:12]
session_id = st.session_state.setdefault("rallyiq_session_id", uuid.uuid4().hex[:12])
session_key = f"{file_hash}_{session_id}"
video_dir = UPLOAD_ROOT
video_dir.mkdir(parents=True, exist_ok=True)
video_path = video_dir / f"{session_key}_{Path(uploaded.name).name}"
if not video_path.exists() or video_path.stat().st_size != len(raw):
    video_path.write_bytes(raw)

cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    st.error("Could not read this video. Try exporting it as H.264 MP4.")
    st.stop()
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
duration = frame_count / source_fps if frame_count else 0.0
if duration > MAX_VIDEO_SECONDS:
    st.error("This public demo is limited to 45 seconds per clip. Trim the video to a single rally or short sequence and upload it again.")
    st.stop()
preview_second = st.slider("Choose a frame for court calibration (seconds)", 0.0, max(0.0, duration), 0.0, 0.5) if duration else 0.0
cap.set(cv2.CAP_PROP_POS_MSEC, preview_second * 1000)
ok, preview_frame = cap.read()
cap.release()
if not ok:
    st.error("Could not decode a preview frame from this video.")
    st.stop()

st.caption(f"{uploaded.name} · {width} × {height} · {source_fps:.1f} FPS · {duration:.1f} seconds")
st.subheader("1. Calibrate the court")
st.write(
    "Enter the pixel coordinates of the **four singles-court corners** shown in the preview. "
    "Use this order: near-left, near-right, far-right, far-left. These points define the court's perspective transform."
)
# Add a coordinate grid so calibration can be done without a separate image editor.
grid_frame = preview_frame.copy()
overlay = grid_frame.copy()
grid_step = max(50, int(round(min(width, height) / 10 / 10) * 10))
for gx in range(0, width, grid_step):
    cv2.line(overlay, (gx, 0), (gx, height), (210, 210, 210), 1)
    cv2.putText(overlay, str(gx), (gx + 3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(overlay, str(gx), (gx + 3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1, cv2.LINE_AA)
for gy in range(0, height, grid_step):
    cv2.line(overlay, (0, gy), (width, gy), (210, 210, 210), 1)
    cv2.putText(overlay, str(gy), (4, max(14, gy - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(overlay, str(gy), (4, max(14, gy - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1, cv2.LINE_AA)

left, right = st.columns([1.2, 1])
with left:
    st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption=f"Calibration preview — grid spacing {grid_step} px", width="stretch")
with right:
    defaults = [
        (int(width * 0.08), int(height * 0.96)),
        (int(width * 0.92), int(height * 0.96)),
        (int(width * 0.72), int(height * 0.18)),
        (int(width * 0.28), int(height * 0.18)),
    ]
    point_names = ["Near-left corner", "Near-right corner", "Far-right corner", "Far-left corner"]
    points = []
    for index, (name, default) in enumerate(zip(point_names, defaults)):
        st.markdown(f"**{index + 1}. {name}**")
        c1, c2 = st.columns(2)
        x = c1.number_input(f"x{index + 1}", min_value=0, max_value=max(1, width - 1), value=max(0, min(width - 1, default[0])), key=f"x_{session_key}_{index}")
        y = c2.number_input(f"y{index + 1}", min_value=0, max_value=max(1, height - 1), value=max(0, min(height - 1, default[1])), key=f"y_{session_key}_{index}")
        points.append((float(x), float(y)))

try:
    mapper = CourtMapper(points)
    calibration_ok = True
except Exception as exc:
    calibration_ok = False
    st.error(f"Court calibration is invalid: {exc}")

st.caption("Calibration is manual in this MVP. The corners should be the intersections of the singles sidelines and baselines, not the doubles lines.")
if calibration_ok:
    marked = overlay.copy()
    polygon = np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(marked, [polygon], True, (40, 220, 70), 3)
    for point_index, (px, py) in enumerate(points, start=1):
        cv2.circle(marked, (int(px), int(py)), 9, (0, 0, 255), -1)
        cv2.putText(marked, str(point_index), (int(px) + 9, int(py) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    st.image(cv2.cvtColor(marked, cv2.COLOR_BGR2RGB), caption="Selected corners — verify the green outline follows the singles court", width="stretch")

st.subheader("2. Run analysis")
c1, c2, c3 = st.columns(3)
with c1:
    sample_fps = st.select_slider("Analysis sampling rate", options=[4.0, 6.0, 8.0, 10.0, 12.0], value=4.0)
with c2:
    confidence = st.slider("Detector confidence threshold", 0.05, 0.50, 0.12, 0.01)
with c3:
    device = st.selectbox("Inference device", ["Auto", "CPU", "CUDA"], index=0)

st.caption("The first run downloads the general-purpose YOLO11n checkpoint. CPU inference works but may be slow; a CUDA-enabled PyTorch install is recommended for longer videos.")

if st.button("Analyze video", type="primary", disabled=not calibration_ok, width="stretch"):
    output_dir = RESULT_ROOT / session_key
    progress = st.progress(0.0)
    status = st.empty()

    def update_progress(fraction, analyzed):
        progress.progress(min(1.0, max(0.0, fraction)))
        status.write(f"Analyzed {analyzed} sampled frames…")

    try:
        with st.spinner("Detecting and tracking players and ball…"):
            result = run_analysis(
                video_path=video_path,
                court_points=points,
                output_dir=output_dir,
                sample_fps=float(sample_fps),
                confidence=float(confidence),
                device=None if device == "Auto" else ("cpu" if device == "CPU" else "0"),
                progress_callback=update_progress,
            )
        st.session_state[f"rallyiq_result_{session_key}"] = result
        st.success("Analysis completed.")
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        st.exception(exc)

result = st.session_state.get(f"rallyiq_result_{session_key}")
if result:
    st.divider()
    st.subheader("3. Match analysis")
    summary = result["summary"]
    metrics = st.columns(5)
    metrics[0].metric("Sampled frames", f"{summary['analyzed_frames']:,}")
    metrics[1].metric("Player track IDs", summary["players_tracked"])
    metrics[2].metric("Ball detection", f"{summary['ball_detection_rate']:.0%}")
    metrics[3].metric("Shot candidates", summary["candidate_shot_events"])
    score = summary["mean_decision_score"]
    metrics[4].metric("Mean tactical score", "—" if score is None else f"{score:.1f}/100")

    if summary["ball_detection_rate"] < 0.35:
        st.warning("Ball detection was sparse. Shot destinations and tactical scores may be unreliable; try a clearer, closer, higher-resolution recording or a lower confidence threshold.")
    st.caption(f"Scoring source: {summary['score_source']}. Candidate events are not confirmed shot contacts.")

    tab1, tab2, tab3, tab4 = st.tabs(["Court map", "Shot events", "Annotated video", "Coach evaluation"])
    with tab1:
        st.plotly_chart(court_figure(result["events"], result["tracks"]), width="stretch")
        st.caption(f"The court map is a perspective-corrected visualization. It displays the two longest player-track segments. The pipeline retained {summary.get('retained_person_detections', 0):,} of {summary.get('raw_person_detections', 0):,} raw person detections after court-region filtering. Track IDs can still fragment after occlusions or missed detections.")
    with tab2:
        events = result["events"]
        if events.empty:
            st.info("No candidate contacts were detected. This often means the ball was too small/occluded for the general-purpose detector, or the camera view was unsuitable.")
        else:
            display_columns = [
                "event_id", "point_id", "timestamp_s", "hitter_id", "shot_type",
                "target_x", "target_y", "open_space_score", "depth_score",
                "margin_score", "decision_score", "candidate_confidence", "score_source",
            ]
            st.dataframe(events[display_columns], width="stretch", hide_index=True)
            st.download_button("Download shot events CSV", result["events_csv"].read_bytes(), file_name="rallyiq_events.csv", mime="text/csv")
        st.download_button("Download all player/ball tracks CSV", result["tracks_csv"].read_bytes(), file_name="rallyiq_tracks.csv", mime="text/csv")
        st.download_button("Download analysis summary JSON", result["summary_json"].read_bytes(), file_name="rallyiq_summary.json", mime="application/json")
    with tab3:
        st.video(str(result["annotated_video"]))
        st.caption("This is a sampled-frame analysis replay, not the original full-frame-rate recording.")
    with tab4:
        st.write("Rate each candidate shot from 1–5 and enter the winning player ID for its point. The template includes both fields. Player IDs are shown in the annotated video; leave the winner blank when it is unclear.")
        events = result["events"]
        if not events.empty:
            labels = pd.DataFrame({"event_id": events.event_id, "coach_rating": [None] * len(events), "point_winner_id": [None] * len(events), "coach_note": [""] * len(events)})
        else:
            labels = pd.DataFrame(columns=["event_id", "coach_rating", "coach_note"])
        st.download_button(
            "Download coach-rating template",
            labels.to_csv(index=False).encode("utf-8"),
            file_name="rallyiq_coach_labels_template.csv",
            mime="text/csv",
        )
        label_file = st.file_uploader("Upload completed coach ratings CSV", type=["csv"], key=f"coach_labels_{session_key}")
        if label_file is not None and not events.empty:
            try:
                coach = pd.read_csv(label_file)
                if not {"event_id", "coach_rating"}.issubset(coach.columns):
                    st.error("The coach CSV must contain event_id and coach_rating columns.")
                else:
                    coach["coach_rating"] = pd.to_numeric(coach["coach_rating"], errors="coerce")
                    label_columns = ["event_id", "coach_rating"]
                    if "point_winner_id" in coach.columns:
                        label_columns.append("point_winner_id")
                    labeled_rows = events.merge(coach[label_columns], on="event_id", how="inner")
                    rated_rows = labeled_rows.dropna(subset=["coach_rating"]).copy()
                    rated_rows = rated_rows[rated_rows.coach_rating.between(1, 5)]
                    if not rated_rows.empty:
                        st.download_button(
                            "Download labeled training rows",
                            rated_rows.to_csv(index=False).encode("utf-8"),
                            file_name="rallyiq_labeled_events.csv",
                            mime="text/csv",
                        )
                    if "point_winner_id" in rated_rows.columns:
                        rated_rows["point_winner_id"] = pd.to_numeric(rated_rows["point_winner_id"], errors="coerce")
                        outcome_rows = rated_rows.dropna(subset=["point_winner_id"]).copy()
                        outcome_rows["hitter_won_point"] = outcome_rows.hitter_id == outcome_rows.point_winner_id
                        if not outcome_rows.empty:
                            outcome_summary = outcome_rows.groupby("hitter_won_point").agg(
                                candidate_events=("event_id", "count"),
                                mean_tactical_score=("decision_score", "mean"),
                                median_tactical_score=("decision_score", "median"),
                            ).reset_index()
                            outcome_summary["hitter_won_point"] = outcome_summary["hitter_won_point"].map({True: "Hitter won point", False: "Hitter lost point"})
                            st.markdown("**Observed outcomes (descriptive)**")
                            st.dataframe(outcome_summary, width="stretch", hide_index=True)
                            st.caption("These are event-level group summaries, not causal estimates. Multiple shots from the same point are correlated; use point- or match-level validation for research claims.")
                    merged = rated_rows.dropna(subset=["decision_score"])
                    if len(merged) >= 3:
                        rho, p_value = spearmanr(merged.coach_rating, merged.decision_score)
                        st.metric("Spearman correlation", f"{rho:.3f}" if np.isfinite(rho) else "not defined")
                        st.caption(f"{len(merged)} matched ratings · p-value {p_value:.4f}. This is descriptive for one reviewed clip, not a validation claim.")
                        st.dataframe(merged[["event_id", "coach_rating", "decision_score", "score_source"]], width="stretch", hide_index=True)
                    else:
                        st.info("At least three matched, valid coach ratings are needed to calculate a correlation.")
            except Exception as exc:
                st.error(f"Could not read coach ratings: {exc}")

    st.divider()
    with st.expander("Privacy and temporary files"):
        st.write("Your upload and generated files are held in temporary storage for this session. Use the button below to delete this session's video and analysis outputs immediately.")
        st.button(
            "Delete my video and analysis files",
            key=f"delete_{session_key}",
            on_click=delete_session_files,
            args=(str(video_path), str(RESULT_ROOT / session_key), f"rallyiq_result_{session_key}"),
        )

st.divider()
st.caption("RallyIQ v0.1 · Research prototype. No automatic winner detection, reliable shot classification, spin estimation, or calibrated decision-quality prediction is claimed.")
