from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import spearmanr

from rallyiq.court import COURT_LENGTH_M, COURT_WIDTH_M, NET_Y_M, CourtMapper
from rallyiq.coach import (
    DURATIONS as COACH_DURATIONS,
    FOCUS_AREAS as COACH_FOCUS_AREAS,
    LEVELS as COACH_LEVELS,
    build_match_brief,
    build_training_plan,
    training_plan_markdown,
)
from rallyiq.court_detection import detect_court_in_frame, detect_court_in_video
from rallyiq.court_editor import (
    COURT_CORNER_COLORS,
    COURT_CORNER_NAMES,
    build_court_editor_drawing,
    extract_court_editor_points,
)
from streamlit_drawable_canvas import st_canvas
from rallyiq.pipeline import run_analysis
from rallyiq.video_quality import assess_video_quality
from rallyiq.tempfiles import cleanup_stale_temp_files
from rallyiq.storage import (
    authenticate_user,
    delete_user,
    export_user_data,
    create_user,
    get_player_track_choice,
    get_player_training_rows,
    list_event_reviews,
    list_matches,
    player_feedback_summary,
    player_history,
    profile_summary,
    save_event_reviews,
    save_match,
    save_player_track,
    save_coach_plan,
    list_coach_plans,
)
from rallyiq.player_feedback_model import (
    delete_private_feedback_model,
    load_private_feedback_model,
    personal_model_path,
    predict_private_self_track_coach_ratings,
    train_private_feedback_model,
)

st.set_page_config(page_title="RallyIQ", page_icon="🎾", layout="wide")
st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    .stApp { background: radial-gradient(ellipse at 12% 0%, rgba(69,154,116,.18), transparent 34%), #071614; }
    .block-container { max-width: 1480px; padding: 1.5rem clamp(1rem, 3vw, 2.6rem) 3.5rem; }
    [data-testid="stHeader"] { background: rgba(7,22,20,.62); backdrop-filter: blur(14px); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg,#0b201b,#081713); border-right: 1px solid #1d3a31; }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
    h1,h2,h3 { letter-spacing: -.035em; color: #effaf5; }
    h1 { font-weight: 820; }
    h2 { font-weight: 760; }
    [data-testid="stMetric"] { background: linear-gradient(145deg,#142e26,#0b1d19); border: 1px solid #294b40; border-radius: 16px; padding: 15px 17px; box-shadow: 0 8px 26px rgba(0,0,0,.13); }
    [data-testid="stMetricLabel"] { color: #a9c9bb; font-size: .82rem; }
    [data-testid="stMetricValue"] { color: #eafff3; font-variant-numeric: tabular-nums; letter-spacing: -.035em; }
    div[data-testid="stTabs"] button { font-weight: 680; border-radius: 10px 10px 0 0; padding: .55rem .9rem; }
    div[data-testid="stFileUploader"] { background: #10251f; border: 1px dashed #477b66; border-radius: 16px; padding: 13px; }
    [data-testid="stFileUploaderDropzone"] { background: rgba(13,38,30,.55); border: 0; }
    div.stButton > button[kind="primary"] { background: linear-gradient(100deg,#62d5a0,#9aefc1); color:#062017; border:0; border-radius:12px; font-weight:820; min-height:3.05rem; box-shadow: 0 8px 24px rgba(85,201,149,.12); }
    div.stButton > button { border-radius:10px; border-color:#365c4e; transition: border-color .15s ease, transform .15s ease, background .15s ease; }
    div.stButton > button:hover { border-color:#7ee0b1; transform:translateY(-1px); }
    [data-testid="stExpander"] { border:1px solid #294b40; border-radius:13px; background:rgba(15,36,30,.55); }
    [data-testid="stAlert"] { border-radius:13px; border:1px solid rgba(126,224,177,.16); }
    [data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid #24483d; border-radius:12px; overflow:hidden; }
    .rally-hero { position:relative; overflow:hidden; border:1px solid #2a5546; border-radius:22px; padding:clamp(22px, 3vw, 34px); background:radial-gradient(circle at 92% 8%,rgba(94,205,153,.16),transparent 32%),linear-gradient(115deg,rgba(27,76,58,.8),rgba(10,31,26,.97)); margin:4px 0 24px; box-shadow:0 18px 48px rgba(0,0,0,.18); }
    .rally-hero h1 { font-size:clamp(2.2rem,4.4vw,3.35rem); line-height:1.04; font-weight:850; letter-spacing:-.055em; color:#f1fff8; }
    .rally-eyebrow { color:#8be6b7; text-transform:uppercase; letter-spacing:.17em; font-size:.72rem; font-weight:820; }
    .rally-sub { color:#bdd4c9; font-size:1rem; margin-top:8px; max-width:760px; line-height:1.55; }
    .rally-workflow { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:8px; margin: -8px 0 22px; }
    .rally-workflow span { display:block; border:1px solid #25493d; border-radius:11px; padding:10px 12px; background:rgba(13,35,28,.7); color:#b7d2c5; font-size:.78rem; font-weight:720; letter-spacing:.02em; }
    .rally-workflow b { color:#8be6b7; margin-right:7px; }
    .coach-panel { border:1px solid #2b5847; background:linear-gradient(135deg,rgba(24,62,47,.78),rgba(9,27,22,.9)); border-radius:16px; padding:18px 20px; margin:8px 0 16px; }
    .coach-eyebrow { color:#8be6b7; text-transform:uppercase; letter-spacing:.14em; font-size:.68rem; font-weight:800; }
    .coach-panel p { color:#c2d9ce; margin:.35rem 0 0; }
    @media (max-width: 700px) { .block-container { padding-top:1rem; } .rally-hero { border-radius:16px; } div[data-testid="stTabs"] button { padding:.45rem .55rem; font-size:.82rem; } .rally-workflow { grid-template-columns:repeat(2,minmax(0,1fr)); } }
    </style>
    <div class="rally-hero">
      <div class="rally-eyebrow">Tennis performance intelligence</div>
      <h1 style="margin:4px 0 0 0">RallyIQ <span style="color:#8be6b7">/</span> Match Lab</h1>
      <div class="rally-sub">A complete tennis development workspace: calibrate your court, review match evidence, understand movement, and build your next practice week.</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    "Upload a match or practice clip to create a video-based report, inspect player movement, review uncertain events, "
    "and turn the session into a focused training plan. "
    "**Local processing stays on your computer. Hosted processing uploads the video to the host.** "
    "Only use footage you have permission to analyze."
)
st.markdown(
    '<div class="rally-workflow"><span><b>01</b> Upload footage</span><span><b>02</b> Calibrate the court</span><span><b>03</b> Review your match</span><span><b>04</b> Train with Coach</span></div>',
    unsafe_allow_html=True,
)

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_VIDEO_SECONDS = 45
ANALYSIS_SCHEMA_VERSION = "2026-12-25.4"


def model_file_fingerprint(path: str | Path) -> dict | None:
    """Return a lightweight checkpoint revision marker for saved review identity."""
    model_path = Path(path)
    try:
        stat = model_path.stat()
    except OSError:
        return None
    return {
        "filename": model_path.name,
        "size_bytes": int(stat.st_size),
        "modified_ns": int(stat.st_mtime_ns),
    }
TEMP_ROOT = Path(tempfile.gettempdir())
UPLOAD_ROOT = TEMP_ROOT / "rallyiq_uploads"
RESULT_ROOT = TEMP_ROOT / "rallyiq_results"

# Best-effort cleanup runs once per Streamlit session, not in a background job.
if not st.session_state.get("rallyiq_stale_file_cleanup_done"):
    cleanup_report = cleanup_stale_temp_files(
        (UPLOAD_ROOT, RESULT_ROOT),
        max_age_seconds=24 * 60 * 60,
    )
    st.session_state["rallyiq_stale_file_cleanup_done"] = True
    st.session_state["rallyiq_stale_file_cleanup_report"] = cleanup_report


def delete_session_files(
    video_path: str,
    result_dir: str,
    result_state_key: str,
    quality_state_key: str,
    court_state_key: str,
) -> None:
    """Delete this session's upload, generated outputs, and cached diagnostics."""
    try:
        Path(video_path).unlink(missing_ok=True)
        shutil.rmtree(result_dir, ignore_errors=True)
        for state_key in (result_state_key, f"{result_state_key}_signature", quality_state_key, court_state_key, f"{court_state_key}_error"):
            st.session_state.pop(state_key, None)
        st.session_state.pop("rallyiq_upload_video", None)
        st.session_state["rallyiq_deletion_complete"] = True
        st.session_state.pop("rallyiq_deletion_error", None)
    except OSError as exc:
        st.session_state["rallyiq_deletion_error"] = str(exc)


def draw_court_markings(frame: np.ndarray, points) -> np.ndarray:
    """Project standard singles-court markings onto the uploaded camera view."""
    mapper = CourtMapper(points)
    height, width = frame.shape[:2]
    canvas = frame.copy()
    lines = [
        ((0.0, 0.0), (COURT_WIDTH_M, 0.0)),
        ((0.0, COURT_LENGTH_M), (COURT_WIDTH_M, COURT_LENGTH_M)),
        ((0.0, 0.0), (0.0, COURT_LENGTH_M)),
        ((COURT_WIDTH_M, 0.0), (COURT_WIDTH_M, COURT_LENGTH_M)),
        ((0.0, 6.40), (COURT_WIDTH_M, 6.40)),
        ((0.0, COURT_LENGTH_M - 6.40), (COURT_WIDTH_M, COURT_LENGTH_M - 6.40)),
        ((COURT_WIDTH_M / 2, 6.40), (COURT_WIDTH_M / 2, COURT_LENGTH_M - 6.40)),
        ((0.0, NET_Y_M), (COURT_WIDTH_M, NET_Y_M)),
    ]
    for start, end in lines:
        p1 = mapper.to_image(start)
        p2 = mapper.to_image(end)
        cv2.line(
            canvas,
            (int(round(p1[0])), int(round(p1[1]))),
            (int(round(p2[0])), int(round(p2[1]))),
            (95, 215, 155),
            2,
            cv2.LINE_AA,
        )
    corners = np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(canvas, [corners], True, (65, 235, 135), 3, cv2.LINE_AA)
    return canvas


def court_figure(events: pd.DataFrame, tracks: pd.DataFrame, show_density: bool = True):
    fig = go.Figure()
    player_rows = tracks[tracks.object_type == "player"].dropna(subset=["court_x", "court_y"]) if not tracks.empty else pd.DataFrame()
    if show_density and len(player_rows) >= 4:
        fig.add_trace(go.Histogram2d(
            x=player_rows.court_x,
            y=player_rows.court_y,
            nbinsx=24,
            nbinsy=48,
            colorscale="Viridis",
            showscale=False,
            opacity=0.58,
            name="Observed player-position density",
            hovertemplate="court x=%{x:.1f}m<br>court y=%{y:.1f}m<br>observations=%{z}<extra></extra>",
        ))
    court_lines = [
        ([0, COURT_WIDTH_M], [0, 0]),
        ([0, COURT_WIDTH_M], [COURT_LENGTH_M, COURT_LENGTH_M]),
        ([0, 0], [0, COURT_LENGTH_M]),
        ([COURT_WIDTH_M, COURT_WIDTH_M], [0, COURT_LENGTH_M]),
        ([0, COURT_WIDTH_M], [6.40, 6.40]),
        ([0, COURT_WIDTH_M], [COURT_LENGTH_M - 6.40, COURT_LENGTH_M - 6.40]),
        ([COURT_WIDTH_M / 2, COURT_WIDTH_M / 2], [6.40, COURT_LENGTH_M - 6.40]),
        ([0, COURT_WIDTH_M], [NET_Y_M, NET_Y_M]),
    ]
    for x, y in court_lines:
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines",
            line=dict(color="#6c9b85", width=2),
            showlegend=False, hoverinfo="skip",
        ))

    if not player_rows.empty:
        longest_player_ids = player_rows.groupby("track_id").size().sort_values(ascending=False).head(2).index
        player_colors = ["#70d6a5", "#78b7ee"]
        for index, track_id in enumerate(longest_player_ids):
            subset = player_rows[player_rows.track_id == track_id]
            fig.add_trace(go.Scatter(
                x=subset.court_x, y=subset.court_y,
                mode="lines+markers",
                name=f"Player {index + 1}",
                marker=dict(size=5, color=player_colors[index]),
                line=dict(width=2, color=player_colors[index]),
                opacity=0.9,
            ))

    fig.update_layout(
        height=620,
        margin=dict(l=12, r=12, t=20, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0b201a",
        font=dict(color="#d8ebe1"),
        xaxis=dict(
            range=[-0.5, COURT_WIDTH_M + 0.5],
            title="Court width (m)",
            scaleanchor="y",
            scaleratio=1,
            gridcolor="#18372d",
            zeroline=False,
        ),
        yaxis=dict(
            range=[-0.5, COURT_LENGTH_M + 0.5],
            title="Court length (m)",
            gridcolor="#18372d",
            zeroline=False,
        ),
        legend=dict(orientation="h", y=1.02),
    )
    return fig



def render_account_sidebar():
    """Optional account login; guests can still analyze without saving history."""
    with st.sidebar:
        st.markdown("## Player account")
        user_id = st.session_state.get("rallyiq_user_id")
        username = st.session_state.get("rallyiq_username")

        if user_id:
            st.success(f"Signed in as {username}")
            stats = profile_summary(user_id)
            c1, c2 = st.columns(2)
            c1.metric("Saved matches", stats["matches_saved"])
            c2.metric("Review labels", stats["review_labels"])
            st.metric("Matches with your track selected", stats["matches_with_self_track"])
            if stats["median_self_distance_per_min"] is not None:
                st.caption(
                    f"Your historical median movement: "
                    f"{stats['median_self_distance_per_min']:.1f} m/min"
                )
            else:
                st.caption("Select your player track in each match to build a personal movement baseline.")
            with st.expander("My saved match history"):
                history = list_matches(user_id, limit=10)
                if history:
                    rows = [
                        {
                            "Date": match["created_at"][:10],
                            "Video": match["video_name"],
                            "Candidate events": match["summary"].get("candidate_shot_events", 0),
                        }
                        for match in history
                    ]
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                else:
                    st.caption("Your saved matches will appear here.")
            if st.button("Sign out", key="rallyiq_sign_out"):
                st.session_state.pop("rallyiq_user_id", None)
                st.session_state.pop("rallyiq_username", None)
                st.rerun()
            st.download_button(
                "Export my account data (JSON)",
                json.dumps(export_user_data(user_id), indent=2).encode("utf-8"),
                file_name=f"rallyiq_account_export_{username}.json",
                mime="application/json",
                key=f"export_account_{user_id}",
            )
            private_model_file = personal_model_path(user_id)
            if private_model_file.exists():
                st.download_button(
                    "Download my private coach-rating model",
                    private_model_file.read_bytes(),
                    file_name="rallyiq_private_coach_rating_model.joblib",
                    mime="application/octet-stream",
                    key=f"download_private_model_{user_id}",
                )
            with st.expander("Delete account and saved data"):
                st.warning("This permanently deletes your account, saved match summaries, player-track selections, and review labels. It does not delete any separate temporary video upload.")
                confirm_delete = st.checkbox("I understand this cannot be undone", key=f"confirm_delete_{user_id}")
                if st.button("Permanently delete my account", disabled=not confirm_delete, key=f"delete_account_{user_id}"):
                    try:
                        deleted = delete_user(user_id)
                        if deleted:
                            st.session_state.pop("rallyiq_user_id", None)
                            st.session_state.pop("rallyiq_username", None)
                            st.success("Account and saved data deleted.")
                            st.rerun()
                    except Exception as exc:
                        st.error(f"Account deletion failed: {exc}")
            st.caption("Saved summaries and review labels are scoped to this account. Uploaded videos are not stored in the account database.")
            return user_id

        st.caption("Guest mode: analysis works normally, but match history and labels are not saved between sessions.")
        mode = st.radio(
            "Account options",
            ["Guest", "Create account", "Sign in"],
            index=0,
            key="rallyiq_account_mode",
        )
        if mode == "Create account":
            with st.form("rallyiq_create_account_form"):
                new_username = st.text_input("Username", max_chars=32)
                new_password = st.text_input("Password (10+ characters)", type="password")
                submitted = st.form_submit_button("Create account")
            if submitted:
                try:
                    account = create_user(new_username, new_password)
                    st.session_state["rallyiq_user_id"] = account["user_id"]
                    st.session_state["rallyiq_username"] = account["username"]
                    st.session_state.pop("rallyiq_account_mode", None)
                    st.success("Account created.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
        elif mode == "Sign in":
            with st.form("rallyiq_sign_in_form"):
                login_username = st.text_input("Username")
                login_password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign in")
            if submitted:
                account = authenticate_user(login_username, login_password)
                if account is None:
                    st.error("Username or password is incorrect.")
                else:
                    st.session_state["rallyiq_user_id"] = account["user_id"]
                    st.session_state["rallyiq_username"] = account["username"]
                    st.session_state.pop("rallyiq_account_mode", None)
                    st.rerun()
        return None


user_id = render_account_sidebar()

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
    st.divider()
    st.markdown(
        '<div class="coach-panel"><div class="coach-eyebrow">RallyIQ Coach Studio · Available without video</div>'
        '<h3 style="margin:.3rem 0 0;color:#effaf5">Build your next practice week</h3>'
        '<p>Choose a development focus and generate a progressive training plan. Upload a match later to add measured movement context.</p></div>',
        unsafe_allow_html=True,
    )
    standalone_plan_key = "rallyiq_standalone_coach_plan"
    with st.form("rallyiq_standalone_coach_form"):
        standalone_left, standalone_right = st.columns(2)
        with standalone_left:
            standalone_focus = st.selectbox("Primary training focus", COACH_FOCUS_AREAS, key="rallyiq_standalone_focus")
            standalone_level = st.selectbox("Current playing level", COACH_LEVELS, index=1, key="rallyiq_standalone_level")
            standalone_goal = st.text_input(
                "Your goal",
                placeholder="Example: improve second-serve reliability",
                max_chars=240,
                key="rallyiq_standalone_goal",
            )
        with standalone_right:
            standalone_frequency = st.select_slider(
                "Court sessions per week", options=[2, 3, 4], value=3,
                key="rallyiq_standalone_frequency",
            )
            standalone_duration = st.selectbox(
                "Minutes per session", COACH_DURATIONS, index=1,
                key="rallyiq_standalone_duration",
            )
            st.caption("Sessions progress from controlled reps to variation and point-like pressure.")
        standalone_generate = st.form_submit_button("Build practice plan", type="primary", width="stretch")
    if standalone_generate:
        try:
            st.session_state[standalone_plan_key] = build_training_plan(
                standalone_focus,
                sessions_per_week=int(standalone_frequency),
                session_minutes=int(standalone_duration),
                experience_level=standalone_level,
                athlete_goal=standalone_goal,
            )
            st.session_state.pop(f"{standalone_plan_key}_saved_id", None)
            st.session_state.pop(f"{standalone_plan_key}_error", None)
        except Exception as exc:
            st.session_state[f"{standalone_plan_key}_error"] = str(exc)
    if st.session_state.get(f"{standalone_plan_key}_error"):
        st.error(st.session_state[f"{standalone_plan_key}_error"])
    if user_id:
        with st.expander("My saved training plans", expanded=False):
            standalone_saved_plans = list_coach_plans(user_id, limit=8)
            if not standalone_saved_plans:
                st.caption("Saved plans will appear here.")
            else:
                for saved_plan in standalone_saved_plans:
                    saved_col, load_col = st.columns([4, 1])
                    saved_col.markdown(f"**{saved_plan['focus']}**")
                    saved_col.caption(
                        f"{saved_plan['created_at'][:10]} · "
                        f"{saved_plan['plan'].get('sessions_per_week', '—')} sessions/week"
                    )
                    if load_col.button("Load", key=f"load_standalone_plan_{saved_plan['plan_id']}"):
                        st.session_state[standalone_plan_key] = saved_plan["plan"]
                        st.session_state[f"{standalone_plan_key}_saved_id"] = saved_plan["plan_id"]
                        st.rerun()
    standalone_plan = st.session_state.get(standalone_plan_key)
    if standalone_plan:
        st.success(
            f"{standalone_plan['sessions_per_week']} sessions · {standalone_plan['session_minutes']} minutes · "
            f"{standalone_plan['experience_level']} · {standalone_plan['focus']}"
        )
        if user_id and not st.session_state.get(f"{standalone_plan_key}_saved_id"):
            if st.button("Save plan to my player account", key="save_standalone_coach_plan"):
                try:
                    st.session_state[f"{standalone_plan_key}_saved_id"] = save_coach_plan(user_id, standalone_plan)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not save your plan: {exc}")
        elif user_id:
            st.caption("This plan is saved to your private player account.")
        standalone_progress_token = st.session_state.get(f"{standalone_plan_key}_saved_id") or "draft"
        for standalone_session in standalone_plan["sessions"]:
            with st.container(border=True):
                st.markdown(f"**{standalone_session['title']}**")
                st.caption(standalone_session["emphasis"])
                warm = standalone_session["warmup"]
                st.checkbox(
                    f"{warm['name']} · {warm['minutes']} min",
                    key=f"standalone_done_{standalone_progress_token}_{standalone_session['number']}_warm",
                )
                st.caption(f"{warm['dose']}  \nCue: {warm['cue']}")
                for drill_index, drill in enumerate(standalone_session["drills"]):
                    st.checkbox(
                        f"{drill['name']} · {drill['minutes']} min",
                        key=f"standalone_done_{standalone_progress_token}_{standalone_session['number']}_{drill_index}",
                    )
                    st.write(drill["setup"])
                    st.caption(f"**Dose:** {drill['dose']}  \n**Cue:** {drill['cue']}  \n**Track:** {drill['success']}")
        st.warning(standalone_plan["safety_note"])
        st.download_button(
            "Download weekly practice plan",
            training_plan_markdown(standalone_plan).encode("utf-8"),
            file_name="rallyiq_weekly_practice_plan.md",
            mime="text/markdown",
            key="download_standalone_coach_plan",
        )
    else:
        st.caption("You can build a practice plan here without uploading footage. Coach Studio adds player-specific clip context after analysis.")
    st.stop()

if uploaded.size > MAX_UPLOAD_BYTES:
    st.error("This demo is limited to 50 MB per video. Trim or compress the clip and try again.")
    st.stop()

raw = uploaded.getvalue()
file_hash = hashlib.sha256(raw).hexdigest()
session_id = st.session_state.setdefault("rallyiq_session_id", uuid.uuid4().hex[:12])
session_key = f"{file_hash[:16]}_{session_id}"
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
source_fps = float(cap.get(cv2.CAP_PROP_FPS))
reported_frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frame_count = (
    int(reported_frame_count)
    if np.isfinite(reported_frame_count) and reported_frame_count > 0
    else 0
)
if not np.isfinite(source_fps) or source_fps <= 0:
    cap.release()
    st.error("This video does not report a valid frame rate. Re-export it as a constant-frame-rate MP4 (H.264) and upload it again.")
    st.stop()
if width <= 0 or height <= 0:
    cap.release()
    st.error("This video does not report valid dimensions. Try re-exporting it as an H.264 MP4.")
    st.stop()

metadata_free_preview = False
if frame_count <= 0:
    # Some valid MP4/MOV containers omit frame-count metadata. Decode only
    # up to the public duration limit plus one frame so the upload cap remains
    # enforceable without trusting the container's estimated duration.
    decoded_frames = 0
    preview_frame = None
    too_long = False
    while True:
        ok, decoded = cap.read()
        if not ok:
            break
        decoded_frames += 1
        if preview_frame is None:
            preview_frame = decoded
        if decoded_frames > MAX_VIDEO_SECONDS * source_fps:
            too_long = True
            break
    cap.release()
    if too_long:
        st.error("This public demo is limited to 45 seconds per clip. Trim the video to a single rally or short sequence and upload it again.")
        st.stop()
    frame_count = decoded_frames
    metadata_free_preview = True
    if frame_count <= 0 or preview_frame is None:
        st.error("No decodable video frames were found. Try exporting the clip as H.264 MP4.")
        st.stop()
    preview_second = 0.0
else:
    duration_from_metadata = frame_count / source_fps
    if duration_from_metadata > MAX_VIDEO_SECONDS:
        cap.release()
        st.error("This public demo is limited to 45 seconds per clip. Trim the video to a single rally or short sequence and upload it again.")
        st.stop()
    preview_second = st.slider(
        "Choose a frame for court calibration (seconds)",
        0.0, max(0.0, duration_from_metadata), 0.0, 0.1
    )
    cap.set(cv2.CAP_PROP_POS_MSEC, preview_second * 1000)
    ok, preview_frame = cap.read()
    cap.release()
    if not ok:
        st.error("Could not decode a preview frame from this video.")
        st.stop()

duration = frame_count / source_fps
st.caption(f"{uploaded.name} · {width} × {height} · {source_fps:.1f} FPS · {duration:.1f} seconds")
if metadata_free_preview:
    st.caption("This container does not report its frame count. RallyIQ decoded the clip to verify its duration; court preview is pinned to the first frame.")

quality_key = f"rallyiq_capture_quality_{session_key}"
if quality_key not in st.session_state:
    with st.spinner("Checking video capture quality..."):
        try:
            st.session_state[quality_key] = assess_video_quality(video_path)
        except Exception as exc:
            st.session_state[quality_key] = {"profile": "Quality check unavailable", "warnings": [str(exc)]}
capture_quality = st.session_state[quality_key]
quality_col1, quality_col2 = st.columns([1, 2])
with quality_col1:
    profile = capture_quality.get("profile", "Capture quality unavailable")
    if profile == "Strong capture conditions":
        st.success(profile)
    elif profile == "Usable with caveats":
        st.warning(profile)
    else:
        st.warning(profile)
with quality_col2:
    warnings = capture_quality.get("warnings", [])
    if warnings:
        for warning in warnings:
            st.caption("- " + warning)
    else:
        st.caption("No major capture-quality issues were detected in the sampled frames. This heuristic check is not an accuracy guarantee.")

with st.expander("Privacy and temporary files"):
    st.write(
        "Uploads and generated analysis files are held in temporary storage. "
        "You can delete the active session's files immediately with the control below. "
        "A new app session also makes a best-effort pass to remove temporary entries older "
        "than 24 hours; this is not a background timer or a guaranteed deletion schedule."
    )
    st.button(
        "Delete my video and analysis files",
        key=f"delete_{session_key}",
        on_click=delete_session_files,
        args=(
            str(video_path),
            str(RESULT_ROOT / session_key),
            f"rallyiq_result_{session_key}",
            f"rallyiq_capture_quality_{session_key}",
            f"rallyiq_court_detection_{session_key}",
        ),
    )
st.subheader("1. Automatic court registration")
court_detection_key = f"rallyiq_court_detection_{session_key}"
if court_detection_key not in st.session_state:
    with st.spinner("Finding court lines across the video..."):
        try:
            st.session_state[court_detection_key] = detect_court_in_video(video_path)
        except Exception as exc:
            st.session_state[court_detection_key] = None
            st.session_state[f"{court_detection_key}_error"] = str(exc)
court_detection = st.session_state[court_detection_key]
court_detection_error = st.session_state.pop(f"{court_detection_key}_error", None)
if court_detection_error:
    st.warning(f"Automatic court detection encountered an error: {court_detection_error}")

default_points = [
    (int(width * 0.08), int(height * 0.96)),
    (int(width * 0.92), int(height * 0.96)),
    (int(width * 0.72), int(height * 0.18)),
    (int(width * 0.28), int(height * 0.18)),
]
if court_detection is not None:
    auto_points = [
        (float(np.clip(x, 0, width - 1)), float(np.clip(y, 0, height - 1)))
        for x, y in court_detection.points
    ]
    score_label = "model keypoint score (uncalibrated)" if court_detection.method.startswith("ResNet-18") else "line-evidence score (uncalibrated)"
    if court_detection.confidence >= 0.58:
        st.success(f"Automatic court registration found the court · {court_detection.confidence:.0%} {score_label}")
    elif court_detection.confidence >= 0.38:
        st.warning(f"Court detected, but verify the green outline · {court_detection.confidence:.0%} {score_label}")
    else:
        st.warning(f"Weak registration evidence · {court_detection.confidence:.0%} {score_label}. Drag the handles to the true singles-court corners.")
    st.caption(f"Method: {court_detection.method} · {court_detection.diagnostics.get('frames_with_detection', 0)} frames contributed detections")
else:
    auto_points = [(float(x), float(y)) for x, y in default_points]
    st.warning("Automatic court detection did not find a reliable quadrilateral. Place all four handles manually.")

# Keep one calibration for the uploaded video. Changing the preview timestamp
# should not discard careful manual corner placement on a fixed camera.
preview_token = int(round(preview_second * 10))
court_points_key = f"rallyiq_court_points_{session_key}"
court_editor_revision_key = f"rallyiq_court_editor_revision_{session_key}"
if court_editor_revision_key not in st.session_state:
    st.session_state[court_editor_revision_key] = 0
if court_points_key not in st.session_state:
    st.session_state[court_points_key] = [[float(x), float(y)] for x, y in auto_points]

button_col1, button_col2 = st.columns(2)
with button_col1:
    if st.button("Reset handles to automatic estimate", key=f"court_reset_{session_key}_{preview_token}", width="stretch"):
        st.session_state[court_points_key] = [[float(x), float(y)] for x, y in auto_points]
        st.session_state[court_editor_revision_key] += 1
        st.rerun()
with button_col2:
    if st.button("Re-detect on this frame", key=f"court_redetect_{session_key}_{preview_token}", width="stretch"):
        with st.spinner("Rechecking court-line geometry on the selected frame..."):
            frame_detection = detect_court_in_frame(preview_frame)
        if frame_detection is None:
            st.warning("No usable court quadrilateral was found on this frame. Keep the current handles or choose a clearer frame.")
        else:
            st.session_state[court_detection_key] = frame_detection
            st.session_state[court_points_key] = [
                [float(np.clip(x, 0, width - 1)), float(np.clip(y, 0, height - 1))]
                for x, y in frame_detection.points
            ]
            st.session_state[court_editor_revision_key] += 1
            st.rerun()

points = [(float(x), float(y)) for x, y in st.session_state[court_points_key]]
st.subheader("2. Calibrate the singles court")
st.write(
    "Drag the four colored handles onto the **four singles-court baseline/sideline intersections**. "
    "Do not use the doubles-alley corners. Select the canvas toolbar's edit toggle first, then drag a handle."
)
st.caption(
    "Corner order: 1 near-left baseline, 2 near-right baseline, "
    "3 far-right baseline, 4 far-left baseline. The green court overlay refreshes after you release a handle."
)
legend_cols = st.columns(4)
for index, (column, name, color) in enumerate(zip(legend_cols, COURT_CORNER_NAMES, COURT_CORNER_COLORS), start=1):
    column.markdown(
        f'<span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{color};margin-right:6px;"></span>'
        f'<span style="font-weight:650;">{index}. {name}</span>',
        unsafe_allow_html=True,
    )

# Keep the interaction canvas at the source aspect ratio, but cap its size so
# it remains usable in a browser. Coordinates are converted back to the
# original decoded frame dimensions before constructing the homography.
editor_scale = min(1.0, 1280.0 / max(width, height))
editor_width = max(1, int(round(width * editor_scale)))
editor_height = max(1, int(round(height * editor_scale)))
try:
    CourtMapper(points)
    editor_geometry_valid = True
except Exception:
    editor_geometry_valid = False
marked_editor_frame = (
    draw_court_markings(preview_frame, points)
    if editor_geometry_valid
    else preview_frame.copy()
)
if (editor_width, editor_height) != (width, height):
    marked_editor_frame = cv2.resize(
        marked_editor_frame, (editor_width, editor_height), interpolation=cv2.INTER_AREA
    )
encoded_ok, encoded_editor_frame = cv2.imencode(
    ".jpg", marked_editor_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90]
)
if not encoded_ok:
    st.error("Could not prepare the court-calibration image.")
    st.stop()

editor_drawing = build_court_editor_drawing(
    points,
    image_width=width,
    image_height=height,
    canvas_width=editor_width,
    canvas_height=editor_height,
)
canvas_result = st_canvas(
    background_image=encoded_editor_frame.tobytes(),
    width=editor_width,
    height=editor_height,
    drawing_mode="point",
    point_display_radius=5,
    stroke_width=2,
    stroke_color="#FFFFFF",
    fill_color="#FFFFFF",
    update_streamlit=True,
    initial_drawing=editor_drawing,
    key=f"court_drag_editor_{session_key}_{preview_token}_{st.session_state[court_editor_revision_key]}",
    max_display_height=780,
)
dragged_points = extract_court_editor_points(
    canvas_result.json_data,
    image_width=width,
    image_height=height,
    canvas_width=editor_width,
    canvas_height=editor_height,
)
if dragged_points is None:
    object_count = len((canvas_result.json_data or {}).get("objects", []))
    circle_count = sum(
        str(obj.get("type", "")).lower() == "circle"
        for obj in (canvas_result.json_data or {}).get("objects", [])
    )
    if object_count and circle_count < 4:
        st.warning("One or more corner handles are missing. Use **Reset handles to automatic estimate** to restore all four.")
else:
    dragged_list = [[float(x), float(y)] for x, y in dragged_points]
    if not np.allclose(np.asarray(dragged_list), np.asarray(points), atol=0.25):
        st.session_state[court_points_key] = dragged_list
        st.rerun()
    points = [(float(x), float(y)) for x, y in dragged_points]

try:
    if any(not (0.0 <= x < width and 0.0 <= y < height) for x, y in points):
        raise ValueError("All four court corners must lie inside the video frame.")
    mapper = CourtMapper(points)
    geometry_valid = True
    calibration_ok = True
except Exception as exc:
    geometry_valid = False
    calibration_ok = False
    st.error(f"Court geometry is invalid: {exc}")

if geometry_valid:
    st.success("Court geometry is valid. Check that the green outline sits directly on the singles sidelines and baselines.")
else:
    st.caption("Analysis stays locked until the four points form a valid, in-frame court quadrilateral.")

st.warning(
    "Automatic registration is only an initial estimate; its evidence score is not a calibrated probability. "
    "Manual handle placement is the final source of court geometry."
)
court_verification_signature = hashlib.sha256(
    json.dumps(
        [[round(float(x), 2), round(float(y), 2)] for x, y in points],
        separators=(",", ":"),
    ).encode("utf-8")
).hexdigest()[:12]
manual_verified = st.checkbox(
    "I have visually verified the four green court boundaries",
    value=False,
    key=f"court_verified_{session_key}_{court_verification_signature}",
    help="Confirm only when the outline follows the singles sidelines and baselines. Changing a handle resets this confirmation.",
)
calibration_ok = calibration_ok and manual_verified
REPOSITORY_ROOT = Path(__file__).resolve().parent
TRACKNET_CHECKPOINT = REPOSITORY_ROOT / "models" / "racketvision" / "balltrack_best.pth"
tracknet_enabled = TRACKNET_CHECKPOINT.exists()
if tracknet_enabled:
    st.success("Tennis-specific ball model available · RacketVision TrackNetV3")
else:
    st.info("Using the general-purpose YOLO ball detector. You can add the public tennis-specific TrackNetV3 model (about 47 MB) below.")
    if st.button("Download pretrained tennis ball model", key="download_tracknet"):
        try:
            from huggingface_hub import hf_hub_download
            with st.spinner("Downloading the official RacketVision TrackNetV3 checkpoint..."):
                cached = hf_hub_download(
                    repo_id="linfeng302/RacketVision-Models",
                    repo_type="model",
                    filename="checkpoints/balltrack_best.pth",
                )
                TRACKNET_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached, TRACKNET_CHECKPOINT)
            st.success("TrackNetV3 installed. RallyIQ will use it on the next analysis.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not download TrackNetV3: {exc}")

st.subheader("3. Run analysis")
c1, c2, c3 = st.columns(3)
with c1:
    sample_fps = st.select_slider(
        "Player and event analysis rate (FPS)",
        options=[4.0, 8.0, 12.0, 15.0, 24.0, 30.0],
        value=24.0 if tracknet_enabled else 12.0,
        help="Controls how often player detection and shot-candidate analysis run. TrackNet ball localization, when installed, still processes every source frame."
    )
with c2:
    confidence = st.slider(
        "YOLO confidence threshold",
        0.05, 0.50, 0.12, 0.01,
        help="Applies to YOLO player detections and the general-purpose ball fallback. It does not change TrackNet's heatmap threshold."
    )
with c3:
    cuda_available = False
    cuda_device_name = None
    try:
        import torch
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_device_name = torch.cuda.get_device_name(0)
    except Exception:
        cuda_available = False
    device_options = ["Auto", "CPU", "CUDA"] if cuda_available else ["CPU"]
    device = st.selectbox("Inference device", device_options, index=0)
    if cuda_available:
        st.caption(f"CUDA available · {cuda_device_name}")
    else:
        st.caption("CPU inference is active on this host.")
pose_enabled = st.checkbox("Enable player pose and movement analysis", value=False, help="Uses the optional YOLO pose model to estimate body keypoints. Adds compute cost; it does not identify racket contact or validate stroke mechanics.")

if tracknet_enabled:
    st.caption(
        "Ball model: pretrained RacketVision TrackNetV3. It predicts at the selected tracking rate while retaining four consecutive source frames as temporal context. "
        "Lower rates reduce model calls and speed up CPU analysis, but make the ball path and trajectory-change review sparser."
    )
else:
    st.info("Ball model: general-purpose YOLO fallback. For tennis-specific ball tracking, download the public TrackNetV3 checkpoint using the instructions in TRAINING.md. A CUDA GPU is recommended.")
st.caption("The Streamlit app analyzes uploaded clips and generates a near-real-time replay. Experimental local webcam tracking is available separately through scripts/live_camera.py; hosted Streamlit sessions cannot access a visitor's webcam.")

analysis_signature = {
    "analysis_schema_version": ANALYSIS_SCHEMA_VERSION,
    "video_sha256": file_hash,
    "court_points_px": [[round(float(x), 2), round(float(y), 2)] for x, y in points],
    "analysis_fps": float(sample_fps),
    "detector_confidence": round(float(confidence), 4),
    "pose_enabled": bool(pose_enabled),
    "inference_device": device,
    "ball_model": "tracknet_v3" if tracknet_enabled else "yolo_coco_sports_ball",
    "tracknet_checkpoint": model_file_fingerprint(
        Path(__file__).resolve().parent / "models" / "racketvision" / "balltrack_best.pth"
    ) if tracknet_enabled else None,
    "court_keypoint_checkpoint": model_file_fingerprint(
        Path(__file__).resolve().parent / "models" / "court_keypoints" / "court_keypoints_best.pt"
    ),
    "trajectory_checkpoint": model_file_fingerprint(
        Path(__file__).resolve().parent / "models" / "trajectory" / "ball_lstm_best.pt"
    ),
    "court_method": court_detection.method if court_detection is not None else "manual",
}
match_key = hashlib.sha256(
    json.dumps(analysis_signature, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()

if st.button("Analyze video", type="primary", disabled=not calibration_ok, width="stretch"):
    output_dir = RESULT_ROOT / session_key
    progress = st.progress(0.0)
    status = st.empty()

    def update_progress(fraction, analyzed):
        progress.progress(min(1.0, max(0.0, fraction)))
        status.write(f"Processed {analyzed:,} frames…")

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
                court_detection=court_detection,
                pose_enabled=pose_enabled,
                capture_quality=capture_quality,
            )
        result_state_key = f"rallyiq_result_{session_key}"
        st.session_state[result_state_key] = result
        st.session_state[f"{result_state_key}_signature"] = match_key
        st.success("Analysis completed.")
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        with st.expander("Technical details", expanded=False):
            st.exception(exc)

result_state_key = f"rallyiq_result_{session_key}"
result = st.session_state.get(result_state_key)
result_signature = st.session_state.get(f"{result_state_key}_signature")
if result is not None and result_signature != match_key:
    result = None
    st.info("Your court calibration or analysis settings changed after the last run. Run analysis again to generate results for the current setup.")
if result and user_id:
    saved_match_state_key = f"rallyiq_match_saved_{user_id}_{match_key}"
    if not st.session_state.get(saved_match_state_key):
        try:
            save_match(
                user_id,
                match_key,
                uploaded.name,
                result["summary"],
                result["events"].to_dict(orient="records"),
                result["summary"].get("player_movement", []),
                trajectory_events=result["trajectory_events"].to_dict(orient="records"),
            )
            st.session_state[saved_match_state_key] = True
        except Exception as exc:
            st.warning(f"Could not save this match to your account: {exc}")
if result:
    st.divider()
    st.subheader("3. Match report")
    summary = result["summary"]
    metrics = st.columns(5)
    metrics[0].metric("Frames analyzed", f"{summary['analyzed_frames']:,}")
    metrics[1].metric("Players tracked", summary["players_tracked"])
    ball_availability = summary.get(
        "ball_observation_availability",
        summary.get("ball_detection_rate", 0.0),
    )
    metrics[2].metric(
        "Ball observation availability",
        f"{ball_availability:.0%}",
        help=(
            "Share of analyzed frames containing at least one ball candidate. "
            "This is output availability, not precision, recall, or localization accuracy. "
            "Actual accuracy requires frame-aligned ground-truth annotations."
        ),
    )
    image_speed = summary.get("median_image_speed_px_s")
    metrics[3].metric("Median image speed", "—" if image_speed is None else f"{image_speed:,.0f} px/s")
    metrics[4].metric("Shot candidates", summary["candidate_shot_events"])

    court_info = summary.get("court_detection", {})
    st.caption(f"Ball model: {summary.get('ball_model', 'unknown')} · Court registration: {court_info.get('method', 'unknown')} · Tactical score: {summary['score_source']}")
    tracknet_info = summary.get("tracknet_inference", {})
    with st.expander("Inference performance & hardware", expanded=False):
        if tracknet_info.get("enabled"):
            throughput = tracknet_info.get("throughput_fps")
            source_rate = float(summary.get("source_fps") or 0.0)
            details = st.columns(4)
            details[0].metric("Model predictions / s", "—" if throughput is None else f"{throughput:.2f}")
            details[1].metric("Inference time", f"{tracknet_info.get('elapsed_seconds', 0.0):.1f} s")
            details[2].metric("Device", str(tracknet_info.get("device") or "unknown").upper())
            details[3].metric("Batch size", tracknet_info.get("batch_size") or "—")
            st.caption(
                f"Analysis cadence: {tracknet_info.get('inference_sampling_fps') or source_rate:.2f} FPS · "
                f"Source-frame coverage: {tracknet_info.get('source_frame_coverage_pct', 100.0):.1f}% · "
                f"Memory layout: {tracknet_info.get('memory_format') or 'default'} · "
                f"CPU threads: {tracknet_info.get('cpu_threads') or 'not applicable'} · "
                f"CUDA mixed precision: {'on' if tracknet_info.get('mixed_precision') else 'off'}"
            )
            inference_cadence = float(tracknet_info.get("inference_sampling_fps") or source_rate or 0.0)
            if throughput is not None and inference_cadence > 0 and throughput < inference_cadence * 0.9:
                slowdown = inference_cadence / max(throughput, 1e-6)
                st.warning(
                    f"TrackNet is processing about {throughput:.2f} selected frames per second, "
                    f"versus your {inference_cadence:.2f} FPS analysis cadence ({slowdown:.1f}× slower than that cadence). "
                    "Lower the tracking rate for a faster, sparser ball path; use a rate near the source FPS for maximum trajectory detail."
                )
        else:
            analysis_rate = float(summary.get("analysis_fps") or 0.0)
            source_rate = float(summary.get("source_fps") or 0.0)
            st.info(
                f"TrackNet is not installed for this run. The YOLO fallback was sampled at "
                f"{analysis_rate:.1f} FPS from a {source_rate:.1f} FPS source."
            )
    st.warning("Image speed is measured in pixels per second, not physical mph. A floor homography cannot directly recover an airborne ball's 3-D position.")
    spin_info = summary.get("spin_readiness", {})
    st.info("Spin analysis: not estimated. " + " ".join(spin_info.get("reasons", [])))
    if summary.get("ball_sampling_warning"):
        st.warning(summary["ball_sampling_warning"])
    if ball_availability < 0.35:
        st.warning("Ball candidates were unavailable in many analyzed frames. Shot destinations and tactical scores may be unreliable; use a closer, sharper, higher-frame-rate recording.")

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(["Court map", "Ball trajectory", "Movement & pose", "Shot review", "Video replay", "Coach labels", "Coach Studio"])
    with tab1:
        show_density = st.checkbox("Show player-position density", value=True, help="Counts sampled player-foot positions on the calibrated court. It is a coverage visualization, not a player heat or effort measurement.")
        st.plotly_chart(court_figure(result["events"], result["tracks"], show_density=show_density), width="stretch")
        st.caption(f"The court map shows player-foot tracks and optional position density. Ball flight is shown separately in image-space coordinates. {summary.get('retained_person_detections', 0):,} of {summary.get('raw_person_detections', 0):,} raw person detections were retained. Track IDs may fragment after occlusions.")
    with tab2:
        kinematics = result["ball_kinematics"]
        usable = kinematics.dropna(subset=["smoothed_x", "smoothed_y"]).copy() if not kinematics.empty else kinematics
        if not usable.empty:
            path_fig = go.Figure()
            observed_points = usable[usable["observed"] == True]
            interpolated_points = usable[usable["interpolated"] == True]
            path_fig.add_trace(go.Scatter(
                x=usable.smoothed_x, y=usable.smoothed_y,
                mode="lines", name="Smoothed flight path",
                line=dict(width=2, color="#70d6a5"),
                hoverinfo="skip",
            ))
            path_fig.add_trace(go.Scatter(
                x=observed_points.smoothed_x, y=observed_points.smoothed_y,
                mode="markers", name="Observed ball centers",
                marker=dict(size=6, color=observed_points.timestamp_s, colorscale="Turbo", showscale=True,
                            colorbar=dict(title="Time (s)")),
                text=observed_points.timestamp_s.map(lambda value: f"{value:.3f}s"),
                hovertemplate="%{text}<br>x=%{x:.0f}px · y=%{y:.0f}px<extra></extra>",
            ))
            if not interpolated_points.empty:
                path_fig.add_trace(go.Scatter(
                    x=interpolated_points.smoothed_x, y=interpolated_points.smoothed_y,
                    mode="markers", name="Short-gap interpolation",
                    marker=dict(size=7, symbol="x", color="#f0b56b"),
                    text=interpolated_points.timestamp_s.map(lambda value: f"{value:.3f}s"),
                    hovertemplate="%{text}<br>interpolated<extra></extra>",
                ))
            trajectory_changes = result.get("trajectory_events", pd.DataFrame())
            if not trajectory_changes.empty:
                path_fig.add_trace(go.Scatter(
                    x=trajectory_changes.pixel_x,
                    y=trajectory_changes.pixel_y,
                    mode="markers",
                    name="Trajectory-change candidates",
                    marker=dict(size=11, symbol="x", color="#ff7f6e", line=dict(width=2)),
                    text=trajectory_changes.event_label,
                    customdata=trajectory_changes.direction_change_deg,
                    hovertemplate="%{text}<br>direction change=%{customdata:.1f}°<extra></extra>",
                ))
            forecast = result.get("trajectory_forecast")
            if forecast and forecast.get("points"):
                last_x = float(observed_points.iloc[-1].smoothed_x)
                last_y = float(observed_points.iloc[-1].smoothed_y)
                forecast_points = forecast["points"]
                forecast_x = [last_x] + [point["pixel_x"] for point in forecast_points]
                forecast_y = [last_y] + [point["pixel_y"] for point in forecast_points]
                path_fig.add_trace(go.Scatter(
                    x=forecast_x, y=forecast_y,
                    mode="lines+markers", name=f"Learned forecast (+{forecast['horizon_seconds']:.2f}s)",
                    line=dict(width=3, color="#f0b56b", dash="dash"),
                    marker=dict(size=7, color="#f0b56b", symbol="diamond"),
                    hovertemplate="forecast x=%{x:.0f}px<br>forecast y=%{y:.0f}px<extra></extra>",
                ))
            path_fig.update_layout(
                height=400, margin=dict(l=12, r=12, t=20, b=10),
                xaxis_title="Image X (pixels)", yaxis_title="Image Y (pixels)",
                yaxis=dict(autorange="reversed"),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#d8ebe1"),
            )
            st.markdown("**Observed 2D ball trajectory**")
            st.plotly_chart(path_fig, width="stretch")

            speed_rows = usable.dropna(subset=["image_speed_px_s"])
            if not speed_rows.empty:
                speed_fig = go.Figure()
                speed_fig.add_trace(go.Scatter(
                    x=speed_rows.timestamp_s, y=speed_rows.image_speed_px_s,
                    mode="lines", name="Image-plane velocity",
                    line=dict(width=2, color="#70d6a5"),
                    hovertemplate="t=%{x:.3f}s<br>%{y:.0f} px/s<extra></extra>",
                ))
                speed_fig.update_layout(
                    height=300, margin=dict(l=12, r=12, t=20, b=10),
                    xaxis_title="Video time (s)", yaxis_title="Image-plane speed (px/s)",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#d8ebe1"),
                )
                st.markdown("**Smoothed apparent image-plane velocity**")
                st.plotly_chart(speed_fig, width="stretch")
            table_rows = usable[usable["observed"] == True]
            columns = ["timestamp_s", "pixel_x", "pixel_y", "image_speed_px_s", "image_direction_deg", "image_acceleration_px_s2"]
            st.dataframe(table_rows[columns], width="stretch", hide_index=True)
            st.caption(f"{len(observed_points):,} observed ball frames · {len(interpolated_points):,} short-gap interpolations · {summary.get('ball_kinematics_fps', 0):.1f} Hz nominal ball-observation rate. Original video timestamps are retained.")
            if forecast and forecast.get("points"):
                st.success(f"Learned short-horizon forecast available · about {forecast['horizon_seconds']:.2f} seconds ahead")
                st.caption("The orange dashed path is a learned image-coordinate forecast, not a physics simulation or a guarantee of the ball's actual path.")
            else:
                forecast_error = summary.get("trajectory_model_error")
                if forecast_error:
                    st.warning(f"Trajectory model unavailable: {forecast_error}")
                st.info(
                    "No usable trajectory forecast is available. A local LSTM checkpoint must include its training FPS, "
                    "the latest observations must match that cadence, and at least 20 continuous observations are required. "
                    "Train or retrain with scripts/train_trajectory_predictor.py."
                )
            st.download_button(
                "Download ball-trajectory observations",
                result["ball_kinematics_csv"].read_bytes(),
                file_name="rallyiq_ball_kinematics.csv",
                mime="text/csv",
            )
        else:
            st.info("No visible ball detections were available for a trajectory.")
        st.caption("Ball flight is shown in image coordinates at the selected analysis cadence, with original video timestamps retained. Velocity and acceleration are apparent image-plane units, not radar-equivalent mph. Interpolated gaps are explicitly tagged. The floor homography is not used to claim an airborne landing point; spin RPM is withheld until a validated seam-tracking model is available.")
    with tab3:
        pose_summary = summary.get("pose_analysis", {})
        if pose_summary.get("enabled"):
            st.success(f"Body-pose inference enabled · {pose_summary.get('pose_observations', 0):,} keypoint observations")
            st.caption("COCO body keypoints can support posture and movement review. They do not identify racket contact, estimate joint torques, or validate stroke technique.")
        else:
            st.info("Body-pose inference is off. Enable it before running the analysis to add upper/lower-body keypoints to the annotated replay.")
        movement = pd.DataFrame(summary.get("player_movement", []))
        if not movement.empty:
            st.markdown("**Court-plane movement summary**")
            st.dataframe(movement, width="stretch", hide_index=True)
            if user_id:
                track_options = movement["track_id"].astype(str).tolist()
                saved_track = get_player_track_choice(user_id, match_key)
                selected_index = track_options.index(saved_track) if saved_track in track_options else 0
                selected_self_track = st.selectbox(
                    "Which detected player are you?",
                    options=track_options,
                    index=selected_index,
                    key=f"self_track_select_{user_id}_{session_key}",
                    help="Select the track that represents you, not your opponent. This choice personalizes only your private history.",
                )
                if st.button("Save my player identity for this match", key=f"save_self_track_{session_key}"):
                    try:
                        save_player_track(user_id, match_key, selected_self_track)
                        st.success("Your player track is saved to your private profile.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not save your track selection: {exc}")
                historical = player_history(user_id)
                if historical:
                    st.markdown("**Your private movement history**")
                    history_frame = pd.DataFrame(historical)
                    st.dataframe(
                        history_frame[["created_at", "video_name", "track_id", "distance_m", "distance_m_per_min", "coverage_area_m2"]],
                        width="stretch", hide_index=True,
                    )
                    if len(history_frame) >= 2:
                        history_plot = go.Figure()
                        history_plot.add_trace(go.Scatter(
                            x=history_frame.created_at, y=history_frame.distance_m_per_min,
                            mode="lines+markers", name="Your movement distance per minute",
                            line=dict(width=2, color="#70d6a5"),
                        ))
                        history_plot.update_layout(
                            height=260, margin=dict(l=8, r=8, t=16, b=8),
                            xaxis_title="Saved match", yaxis_title="Distance per minute (m/min)",
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#d8ebe1"),
                        )
                        st.plotly_chart(history_plot, width="stretch")
                    st.caption("Only matches where you explicitly selected your own player track contribute to this history. These descriptive values are not rankings or validated fitness metrics.")
                feedback = player_feedback_summary(user_id)
                if feedback["reviewed_candidate_events"]:
                    st.markdown("**Your coach-reviewed stroke profile**")
                    f1, f2, f3 = st.columns(3)
                    f1.metric("Reviewed candidates", feedback["reviewed_candidate_events"])
                    f2.metric("Confirmed contacts", feedback["contact_confirmed_events"])
                    f3.metric("Contact confirmation rate", "—" if feedback["contact_confirmation_rate"] is None else f"{feedback['contact_confirmation_rate']:.0%}")
                    if feedback["shot_type_summary"]:
                        st.dataframe(pd.DataFrame(feedback["shot_type_summary"]), width="stretch", hide_index=True)
                    st.caption("These statistics use only coach-reviewed events whose hitter matches your saved player track. Ratings are descriptive and depend on the reviewing coach and sample size.")
                else:
                    st.caption("Your coach-reviewed stroke profile will appear after you confirm and label events attributed to your selected player track.")
                st.markdown("**Your private AI model**")
                training_rows = get_player_training_rows(user_id)
                training_match_count = len({row["user_match_key"] for row in training_rows})
                training_col1, training_col2 = st.columns(2)
                training_col1.metric("Rated self-hit examples", len(training_rows))
                training_col2.metric("Matches represented", training_match_count)
                if training_rows:
                    rating_values = pd.to_numeric(pd.Series([row["coach_rating"] for row in training_rows]), errors="coerce").dropna()
                    rating_counts = rating_values.value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
                    rating_fig = go.Figure(go.Bar(
                        x=[str(value) for value in rating_counts.index],
                        y=rating_counts.values,
                        marker_color="#70d6a5",
                        hovertemplate="Coach rating %{x}<br>Events=%{y}<extra></extra>",
                    ))
                    rating_fig.update_layout(
                        height=220,
                        margin=dict(l=8, r=8, t=12, b=8),
                        xaxis_title="Coach rating (1–5)",
                        yaxis_title="Reviewed events",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#d8ebe1"),
                    )
                    st.plotly_chart(rating_fig, width="stretch")
                    if len(rating_values):
                        st.caption(f"Rating mean {rating_values.mean():.2f} · standard deviation {rating_values.std(ddof=0):.2f}. These describe the supplied coach labels, not objective shot quality.")
                st.caption("This optional model learns only how your own coach has historically rated your confirmed, self-hit events. It does not train the shared vision model or produce a tactical shot-quality score.")
                training_result_key = f"private_feedback_training_{user_id}"
                last_training_result = st.session_state.get(training_result_key)
                if last_training_result:
                    if last_training_result.get("status") == "saved":
                        metrics = last_training_result["metrics"]
                        st.success(f"Private model saved · held-out MAE {metrics['mae']:.2f} vs mean baseline {metrics['mean_baseline_mae']:.2f} across {metrics['test_matches']} unseen match(es).")
                    elif last_training_result.get("status") == "not_better_than_baseline":
                        st.warning("The latest private model did not beat the held-out baseline, so it was not saved. Any previous model remains unchanged.")
                    elif last_training_result.get("status") == "insufficient_data":
                        st.info(last_training_result.get("message", "More reviewed examples are needed before training."))
                if st.button(
                    "Train / update my private coach-rating model",
                    key=f"train_private_feedback_model_{user_id}",
                    disabled=(len(training_rows) < 30 or training_match_count < 3),
                ):
                    with st.spinner("Training and evaluating your private model on held-out matches..."):
                        training_outcome = train_private_feedback_model(user_id)
                    st.session_state[training_result_key] = training_outcome
                    st.rerun()
                private_model_error = None
                try:
                    private_model = load_private_feedback_model(user_id)
                except Exception as exc:
                    private_model = None
                    private_model_error = str(exc)
                if private_model:
                    model_metrics = private_model["metadata"]["metrics"]
                    st.caption(f"Active private model · {model_metrics['examples']} examples from {model_metrics['matches']} matches · MAE {model_metrics['mae']:.2f}. Predictions are coach-rating estimates, not calibrated performance scores.")
                elif private_model_error:
                    st.error(f"Your private model could not be loaded: {private_model_error}. A new model can replace it after a successful training run.")
                else:
                    st.caption("Training unlocks after 30 coach-rated, confirmed self-hit events across at least 3 matches.")
                if private_model or private_model_error:
                    with st.expander("Delete my private coach-rating model"):
                        st.warning("This removes only your private model file. Your match history and coach labels remain available, so you can retrain later.")
                        confirm_model_delete = st.checkbox("I understand the private model will be deleted", key=f"confirm_private_model_delete_{user_id}")
                        if st.button("Delete private model", disabled=not confirm_model_delete, key=f"delete_private_model_{user_id}"):
                            try:
                                delete_private_feedback_model(user_id)
                                st.session_state.pop(training_result_key, None)
                                st.success("Private coach-rating model deleted. Your saved labels and match history were kept.")
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Could not delete your private model: {exc}")
                if not historical:
                    st.info("Save your player track in this match to start your private development history.")
            else:
                st.caption("Sign in to assign your player track and build a private development history across matches.")
        else:
            st.info("No sufficiently continuous player tracks were available for movement metrics.")
        st.download_button("Download pose keypoints CSV", result["poses_csv"].read_bytes(), file_name="rallyiq_poses.csv", mime="text/csv")
        st.download_button("Download player movement CSV", result["player_movement_csv"].read_bytes(), file_name="rallyiq_player_movement.csv", mime="text/csv")
    with tab4:
        trajectory_changes = result["trajectory_events"]
        st.markdown("**Independent ball-path change candidates**")
        st.caption("Abrupt path changes may be caused by racket contact, a bounce, occlusion, tracking switches, or detector noise. They are not classified as confirmed hits or bounces.")
        if trajectory_changes.empty:
            st.info("No sufficiently continuous, high-confidence trajectory changes were found. This layer works best with TrackNetV3 and original-frame-rate video.")
        else:
            st.dataframe(trajectory_changes, width="stretch", hide_index=True)
            trajectory_review = trajectory_changes[["trajectory_event_id", "timestamp_s", "direction_change_deg", "nearest_player_id", "vertical_velocity_reversal", "possible_bounce_candidate", "suggested_cause", "event_label"]].copy()
            trajectory_review = trajectory_review.rename(columns={"trajectory_event_id": "event_id", "event_label": "initial_context"})
            trajectory_review["reviewed"] = False
            trajectory_review["corrected_shot_type"] = "unclear"
            trajectory_review["coach_rating"] = None
            trajectory_review["coach_note"] = ""
            if user_id:
                saved_trajectory_reviews = list_event_reviews(user_id, match_key)
                saved_trajectory_by_id = {row["event_id"]: row for row in saved_trajectory_reviews}
                for row_index, event_id in enumerate(trajectory_review["event_id"]):
                    saved = saved_trajectory_by_id.get(event_id)
                    if saved:
                        trajectory_review.at[row_index, "reviewed"] = bool(saved["reviewed"])
                        trajectory_review.at[row_index, "corrected_shot_type"] = saved["corrected_shot_type"] or "unclear"
                        trajectory_review.at[row_index, "coach_rating"] = saved["coach_rating"]
                        trajectory_review.at[row_index, "coach_note"] = saved["coach_note"] or ""
            edited_trajectory_review = st.data_editor(
                trajectory_review,
                key=f"trajectory_review_{user_id or 'guest'}_{session_key}",
                width="stretch",
                hide_index=True,
                disabled=["event_id", "timestamp_s", "direction_change_deg", "nearest_player_id", "vertical_velocity_reversal", "possible_bounce_candidate", "suggested_cause", "initial_context"],
                column_config={
                    "reviewed": st.column_config.CheckboxColumn("Reviewed"),
                    "corrected_shot_type": st.column_config.SelectboxColumn(
                        "Likely cause",
                        options=["unclear", "possible racket contact", "possible bounce", "tracking error", "not an event"],
                    ),
                    "coach_rating": st.column_config.NumberColumn("Confidence (1–5)", min_value=1, max_value=5, step=1),
                    "coach_note": st.column_config.TextColumn("Coach note", max_chars=240),
                },
            )
            if user_id and st.button("Save trajectory reviews privately", key=f"save_trajectory_review_{session_key}"):
                save_event_reviews(user_id, match_key, edited_trajectory_review.to_dict(orient="records"))
                st.success("Trajectory-change reviews saved privately.")
                st.rerun()
            st.download_button(
                "Download trajectory-change candidates",
                result["trajectory_events_csv"].read_bytes(),
                file_name="rallyiq_trajectory_change_events.csv",
                mime="text/csv",
            )
            st.download_button(
                "Download trajectory-change review labels",
                edited_trajectory_review.to_csv(index=False).encode("utf-8"),
                file_name="rallyiq_trajectory_change_reviews.csv",
                mime="text/csv",
            )
        st.divider()
        events = result["events"]
        if events.empty:
            st.info("No candidate contacts were detected. The ball may be too small, blurred, or occluded in this camera view.")
        else:
            st.caption("These are machine-generated contact candidates, not confirmed strokes. Review them before using the rows as training labels.")
            st.info("Court-plane ball coordinates are diagnostic projections only. RallyIQ withholds the tactical decision score until it can verify a bounce or landing point; candidate contacts and projected positions are not ground truth.")
            display_columns = [
                "event_id", "point_id", "timestamp_s", "hitter_id", "shot_type",
                "projected_court_x", "projected_court_y", "open_space_score", "depth_score",
                "margin_score", "decision_score", "candidate_confidence", "score_source",
            ]
            st.dataframe(events[display_columns], width="stretch", hide_index=True)
            st.markdown("**Review and label candidate events**")
            review = events[["event_id", "timestamp_s", "hitter_id", "shot_type", "candidate_confidence", "decision_score"]].copy()
            review = review.rename(columns={"shot_type": "initial_shot_type", "decision_score": "heuristic_score"})
            private_rating_prediction = None
            private_model_error = None
            if user_id:
                try:
                    private_model = load_private_feedback_model(user_id)
                except Exception as exc:
                    private_model = None
                    private_model_error = str(exc)
                if private_model is not None:
                    self_track_choice = get_player_track_choice(user_id, match_key)
                    private_rating_prediction = predict_private_self_track_coach_ratings(
                        user_id, events, self_track_choice
                    )
                    if private_rating_prediction is not None:
                        review["private_model_coach_rating_estimate"] = np.nan
                        for event_id, rating in private_rating_prediction.items():
                            review.loc[review["event_id"] == event_id, "private_model_coach_rating_estimate"] = rating
                        st.caption("Your private model estimates your historical coach-rating pattern only on events attributed to your selected player track. Opponent rows are blank. This is not a tactical-quality score and is not used in the match decision score.")
                elif private_model_error:
                    st.warning(f"Your private model could not be loaded: {private_model_error}. The original event review remains available.")
            review["reviewed"] = False
            review["contact_confirmed"] = False
            review["corrected_shot_type"] = "unclassified"
            review["coach_rating"] = None
            review["point_winner_id"] = None
            review["coach_note"] = ""
            if user_id:
                saved_review_rows = list_event_reviews(user_id, match_key)
                saved_review_by_id = {row["event_id"]: row for row in saved_review_rows}
                for row_index, event_id in enumerate(review["event_id"]):
                    saved = saved_review_by_id.get(event_id)
                    if saved:
                        review.at[row_index, "reviewed"] = bool(saved["reviewed"])
                        review.at[row_index, "contact_confirmed"] = bool(saved["contact_confirmed"])
                        review.at[row_index, "corrected_shot_type"] = saved["corrected_shot_type"] or "unclassified"
                        review.at[row_index, "coach_rating"] = saved["coach_rating"]
                        review.at[row_index, "point_winner_id"] = saved["point_winner_id"]
                        review.at[row_index, "coach_note"] = saved["coach_note"] or ""
            review_owner = user_id or "guest"
            review_column_config = {
                "reviewed": st.column_config.CheckboxColumn("Reviewed"),
                "contact_confirmed": st.column_config.CheckboxColumn("Real racket contact?"),
                "corrected_shot_type": st.column_config.SelectboxColumn(
                    "Corrected shot type",
                    options=["unclassified", "serve", "forehand", "backhand", "volley", "overhead", "other", "not a contact"],
                ),
                "coach_rating": st.column_config.NumberColumn("Coach rating (1–5)", min_value=1, max_value=5, step=1),
                "point_winner_id": st.column_config.NumberColumn("Point winner ID", min_value=1, step=1),
                "coach_note": st.column_config.TextColumn("Coach note", max_chars=240),
            }
            review_disabled_columns = [
                "event_id", "timestamp_s", "hitter_id", "initial_shot_type",
                "candidate_confidence", "heuristic_score",
            ]
            if "private_model_coach_rating_estimate" in review.columns:
                review_disabled_columns.append("private_model_coach_rating_estimate")
                review_column_config["private_model_coach_rating_estimate"] = st.column_config.NumberColumn(
                    "Your model estimated coach rating (1–5)",
                    min_value=1,
                    max_value=5,
                    format="%.2f",
                )
            edited_review = st.data_editor(
                review,
                key=f"event_review_{review_owner}_{session_key}",
                width="stretch",
                hide_index=True,
                disabled=review_disabled_columns,
                column_config=review_column_config,
            )
            labels = edited_review[["event_id", "reviewed", "contact_confirmed", "corrected_shot_type", "coach_rating", "point_winner_id", "coach_note"]]
            reviewed_events = events.merge(labels, on="event_id", how="left")
            if user_id:
                if st.button("Save review labels privately to my account", key=f"save_labels_{session_key}"):
                    try:
                        save_event_reviews(user_id, match_key, labels.to_dict(orient="records"))
                        st.success("Review labels saved to your account.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not save review labels: {exc}")
            else:
                st.caption("Sign in or create an account in the sidebar to keep these review labels between sessions.")
            st.download_button(
                "Download reviewed events for future training",
                reviewed_events.to_csv(index=False).encode("utf-8"),
                file_name="rallyiq_reviewed_events.csv",
                mime="text/csv",
            )
            st.download_button("Download original candidate events CSV", result["events_csv"].read_bytes(), file_name="rallyiq_events.csv", mime="text/csv")
        st.download_button("Download all player/ball tracks CSV", result["tracks_csv"].read_bytes(), file_name="rallyiq_tracks.csv", mime="text/csv")
        st.download_button("Download ball-trajectory observations CSV", result["ball_kinematics_csv"].read_bytes(), file_name="rallyiq_ball_kinematics.csv", mime="text/csv")
        st.download_button("Download analysis summary JSON", result["summary_json"].read_bytes(), file_name="rallyiq_summary.json", mime="application/json")
    with tab5:
        st.video(str(result["annotated_video"]))
        st.caption("This is a sampled-frame analysis replay, not the original full-frame-rate recording.")
    with tab6:
        st.write("Rate each candidate shot from 1–5 and enter the winning player ID for its point. The template includes both fields. Player IDs are shown in the annotated video; leave the winner blank when it is unclear.")
        events = result["events"]
        if not events.empty:
            labels = pd.DataFrame({"event_id": events.event_id, "coach_rating": [None] * len(events), "point_winner_id": [None] * len(events), "coach_note": [""] * len(events)})
        else:
            labels = pd.DataFrame(columns=["event_id", "coach_rating", "point_winner_id", "coach_note"])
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


    with tab7:
        st.markdown(
            '<div class="coach-panel"><div class="coach-eyebrow">RallyIQ Coach · Development studio</div><h3 style="margin:.3rem 0 0;color:#effaf5">Turn match review into your next practice</h3><p>Use the measured parts of this clip as context, choose a skill to develop, and build a progressive week of on-court work.</p></div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Coach Studio is a rules-based training assistant in this prototype, not a generative AI or a replacement for an in-person coach. "
            "It will not claim to diagnose strokes from sparse tracking."
        )

        player_tracks = result["tracks"]
        player_rows = (
            player_tracks[player_tracks["object_type"] == "player"]
            if not player_tracks.empty and {"object_type", "track_id"}.issubset(player_tracks.columns)
            else pd.DataFrame()
        )
        player_counts = (
            player_rows.groupby(player_rows["track_id"].astype(str)).size().sort_values(ascending=False)
            if not player_rows.empty else pd.Series(dtype=int)
        )
        player_options = player_counts.index.tolist()
        if player_options:
            saved_player = get_player_track_choice(user_id, match_key) if user_id else None
            default_index = player_options.index(str(saved_player)) if saved_player is not None and str(saved_player) in player_options else 0
            selected_coach_player = st.selectbox(
                "Which player should Coach focus on?",
                player_options,
                index=default_index,
                format_func=lambda value: f"Player {value.rsplit('_', 1)[-1]} · {int(player_counts.get(value, 0)):,} position samples",
                key=f"coach_player_select_{session_key}",
            )
        else:
            selected_coach_player = None
            st.warning("No player tracks were available in this clip. Coach can still build a general practice plan, but player-specific movement context is unavailable.")

        brief = build_match_brief(summary, player_tracks, selected_coach_player)
        st.markdown("#### What this clip actually measured")
        movement = brief["movement"]
        ball_availability = brief["ball_observation_availability"]
        overview = st.columns(5)
        overview[0].metric("Player samples", f"{brief['player_position_samples']:,}")
        duration_value = movement.get("tracked_duration_s")
        overview[1].metric("Tracked duration", "—" if duration_value is None else f"{float(duration_value):.1f} s")
        distance_value = movement.get("distance_m")
        overview[2].metric("Estimated movement", "—" if distance_value is None else f"{float(distance_value):.1f} m")
        coverage_value = movement.get("coverage_pct_of_singles_court")
        overview[3].metric("Court coverage", "—" if coverage_value is None else f"{float(coverage_value):.1f}%")
        overview[4].metric("Ball availability", "—" if ball_availability is None else f"{ball_availability:.0%}")

        if movement:
            st.write(
                f"**{selected_coach_player} snapshot:** {movement.get('position_samples', 0):,} mapped positions across "
                f"{float(movement.get('tracked_duration_s') or 0):.1f} seconds of valid movement segments. "
                f"Approximate mapped path length: {float(movement.get('distance_m') or 0):.1f} m."
            )
            st.caption(
                "Movement distance and court coverage are derived from sampled player-foot positions and your manual court calibration. "
                "They are not GPS measurements, fitness tests, stroke assessments, or comparisons to a normative benchmark."
            )
        else:
            st.info("Select a player with a sufficiently continuous track to unlock a descriptive movement snapshot.")
        with st.expander("Evidence quality and important limitations", expanded=brief["is_low_evidence"]):
            if brief["warnings"]:
                for warning in brief["warnings"]:
                    st.warning(warning)
            else:
                st.success("No major data-quality warning was raised for this clip. This still does not validate detector accuracy or shot classification.")
            analysis_rate_label = "—" if brief["analysis_fps"] is None else f"{brief['analysis_fps']:.1f} FPS"
            st.caption(
                f"Analyzed frames: {brief['analyzed_frames']:,} · analysis cadence: {analysis_rate_label} · "
                f"contact candidates: {brief['candidate_shot_events']} · trajectory-change candidates: {brief['trajectory_change_candidates']}."
            )

        plan_key = f"rallyiq_coach_plan_{session_key}"
        if user_id:
            with st.expander("My saved training plans", expanded=False):
                saved_plans = list_coach_plans(user_id, limit=8)
                if not saved_plans:
                    st.caption("Plans saved to your player account will appear here.")
                else:
                    for saved_plan in saved_plans:
                        saved_col, load_col = st.columns([4, 1])
                        saved_col.markdown(f"**{saved_plan['focus']}**")
                        saved_col.caption(
                            f"{saved_plan['created_at'][:10]} · "
                            f"{saved_plan['plan'].get('sessions_per_week', '—')} sessions/week · "
                            f"{saved_plan['plan'].get('session_minutes', '—')} min/session"
                        )
                        if load_col.button("Load", key=f"load_coach_plan_{session_key}_{saved_plan['plan_id']}"):
                            st.session_state[plan_key] = saved_plan["plan"]
                            st.session_state[f"{plan_key}_saved_id"] = saved_plan["plan_id"]
                            st.rerun()
        else:
            st.caption("Sign in or create a player account to save training plans across sessions and devices.")

        st.divider()
        st.markdown("#### Build your next practice week")
        with st.form(f"coach_plan_form_{session_key}"):
            form_col1, form_col2 = st.columns(2)
            with form_col1:
                coach_focus = st.selectbox("Primary training focus", COACH_FOCUS_AREAS, key=f"coach_focus_{session_key}")
                coach_level = st.selectbox("Current playing level", COACH_LEVELS, index=1, key=f"coach_level_{session_key}")
                coach_goal = st.text_input(
                    "Your goal",
                    placeholder="Example: make 7 of 10 second serves and recover for the next ball",
                    max_chars=240,
                    key=f"coach_goal_{session_key}",
                )
            with form_col2:
                coach_frequency = st.select_slider("Court sessions per week", options=[2, 3, 4], value=3, key=f"coach_frequency_{session_key}")
                coach_duration = st.selectbox("Minutes per session", COACH_DURATIONS, index=1, key=f"coach_duration_{session_key}")
                st.caption("The plan progresses from controlled repetitions to variation and point-like pressure.")
            generate_plan = st.form_submit_button("Build my practice plan", type="primary", width="stretch")

        if generate_plan:
            try:
                st.session_state[plan_key] = build_training_plan(
                    coach_focus,
                    sessions_per_week=int(coach_frequency),
                    session_minutes=int(coach_duration),
                    experience_level=coach_level,
                    athlete_goal=coach_goal,
                )
                st.session_state.pop(f"{plan_key}_saved_id", None)
                st.session_state[f"{plan_key}_error"] = None
            except Exception as exc:
                st.session_state[f"{plan_key}_error"] = str(exc)
        plan_error = st.session_state.get(f"{plan_key}_error")
        if plan_error:
            st.error(f"Could not build the practice plan: {plan_error}")
        plan = st.session_state.get(plan_key)
        if plan:
            if user_id and not st.session_state.get(f"{plan_key}_saved_id"):
                if st.button("Save this plan to my player account", key=f"save_coach_plan_{session_key}"):
                    try:
                        saved_id = save_coach_plan(user_id, plan, match_key)
                        st.session_state[f"{plan_key}_saved_id"] = saved_id
                        st.success("Training plan saved to your private account.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not save your training plan: {exc}")
            elif user_id:
                st.caption("This plan is saved to your player account.")
            total_blocks = sum(1 + len(session["drills"]) for session in plan["sessions"])
            done_blocks = 0
            st.success(
                f"{plan['sessions_per_week']} sessions · {plan['session_minutes']} minutes each · "
                f"{plan['experience_level']} · Focus: {plan['focus']}"
            )
            if plan.get("athlete_goal"):
                st.write(f"**Goal:** {plan['athlete_goal']}")
            st.caption("Check off each block as you complete it. Completion marks stay in this browser session.")
            plan_state_token = st.session_state.get(f"{plan_key}_saved_id") or hashlib.sha256(
                json.dumps(plan, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()[:10]
            for session in plan["sessions"]:
                with st.container(border=True):
                    st.markdown(f"**{session['title']}**")
                    st.caption(session["emphasis"])
                    warm = session["warmup"]
                    if st.checkbox(f"{warm['name']} · {warm['minutes']} min", key=f"coach_done_{session_key}_{plan_state_token}_{session['number']}_warm"):
                        done_blocks += 1
                    st.caption(f"{warm['dose']}  \nCue: {warm['cue']}")
                    for drill_index, drill in enumerate(session["drills"]):
                        if st.checkbox(
                            f"{drill['name']} · {drill['minutes']} min",
                            key=f"coach_done_{session_key}_{plan_state_token}_{session['number']}_{drill_index}",
                        ):
                            done_blocks += 1
                        st.write(drill["setup"])
                        details_col1, details_col2 = st.columns(2)
                        details_col1.caption(f"**Dose:** {drill['dose']}")
                        details_col2.caption(f"**Intensity:** {drill['intensity']}")
                        st.caption(f"**Coaching cue:** {drill['cue']}  \n**Track:** {drill['success']}")
            st.progress(done_blocks / max(1, total_blocks), text=f"{done_blocks}/{total_blocks} practice blocks completed")
            st.warning(plan["safety_note"])
            st.download_button(
                "Download this week's coaching plan",
                training_plan_markdown(plan).encode("utf-8"),
                file_name="rallyiq_weekly_practice_plan.md",
                mime="text/markdown",
                key=f"coach_plan_download_{session_key}",
            )
        else:
            st.info("Choose a focus and build your first practice week. Your plan will be saved for this match for the current app session.")

        st.divider()
        st.markdown("#### Coach's review checklist")
        st.write(
            "Use these questions after each practice: Did I start balanced? Did I choose a target before contact? "
            "Did I recover after the shot? Could I repeat the same quality when the feed became less predictable?"
        )
        st.caption(
            "The strongest next version of RallyIQ Coach will compare repeated, manually reviewed clips over time. "
            "One short video cannot establish your strengths, weaknesses, or long-term progress."
        )


st.divider()
st.caption("RallyIQ · Research prototype. Automatic court registration is a geometry-first estimate; physical ball speed, spin RPM, shot contacts, and tactical ratings require further validated models.")
