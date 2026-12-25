"""Evidence-aware post-match coaching and progressive tennis practice plans.

The prototype separates measured clip observations from skill diagnoses.
Vision-derived metrics are descriptive, not validated technique or fitness scores.
"""
from __future__ import annotations
import math
from typing import Any
import pandas as pd

FOCUS_AREAS = (
    "Footwork and recovery", "Forehand consistency", "Backhand consistency",
    "Serve and first ball", "Return of serve", "Volley and transition",
    "Rally tolerance", "Match patterns and decision-making",
)
LEVELS = ("Beginner", "Intermediate", "Advanced")
DURATIONS = (30, 45, 60, 75)

# Each item is a self-contained drill template: setup, work dose, coaching cue,
# and a measurable outcome. These are training suggestions, not diagnoses.
_DRILLS = {
"Footwork and recovery": [
("Split-step and first move","Start near the middle of the baseline. A partner points or feeds left/right; split-step as the feed begins.","4 rounds of 5 feeds each direction","Land balanced, push off the outside leg, and move before reaching for the ball.","Count balanced first moves and recoveries, not raw speed."),
("Hit, recover, reset","Feed alternating forehands and backhands. Recover toward a sensible base position after every shot.","4 × 90-second rounds; 45 seconds rest","Recover as the ball leaves your strings; do not admire the shot.","Count how often you reach the next contact in balance."),
("Two-direction live-ball constraint","Cooperative rally. Feeder alternates short/wide and deep/central balls unpredictably.","3 × 2-minute rounds","Use small adjustment steps near contact and regain position after the hit.","Record recoveries completed before the opponent's next contact.")],
"Forehand consistency": [
("Crosscourt rally ladder","Rally crosscourt from behind the baseline using a large diagonal target zone.","5 attempts to reach 8 consecutive balls; reset after an error","Create height and net clearance first; accelerate only while keeping contact in front.","Best consecutive-ball count and errors into the net/long."),
("Depth before direction","Feed 20 forehands. Aim deep through the middle before attempting sharper angles.","2 sets of 10 balls","Use repeatable preparation and contact spacing on every repetition.","Count balls landing beyond the service line and inside the baseline."),
("Forehand plus recovery","Feed one ball to the forehand corner, then one to the opposite side.","4 × 6 two-ball patterns","Finish balanced, recover toward the next likely reply, and avoid over-running the first ball.","Count patterns where both shots are controlled and you recover in time.")],
"Backhand consistency": [
("Backhand crosscourt tolerance","Cooperative backhand-to-backhand rally with a wide target lane.","5 attempts to reach 8 consecutive balls","Prepare early, keep your head steady through contact, and prioritize margin over pace.","Best consecutive-ball count and miss direction."),
("Backhand depth ladder","Feed 20 backhands. Alternate deep-middle and deep-crosscourt targets.","2 sets of 10 balls","Use the same preparation for both targets; avoid a late wrist flick.","Count deep, in-court targets separately for each direction."),
("Backhand under movement","Feed one ball toward the backhand side, then one toward the middle.","4 × 6 two-ball patterns","Create space with your feet before the swing and recover after contact.","Count balanced contacts and controlled second balls.")],
"Serve and first ball": [
("Serve target blocks","Choose one large target in each service box. Alternate targets rather than chasing maximum speed.","3 sets of 10 serves; 60–90 seconds rest","Use a repeatable toss and balanced finish. Stop if shoulder pain appears.","Record first-serve-in percentage and target hits out of 20."),
("Serve plus one","Serve, recover, then play the next ball to a planned safe target.","4 × 5 points from each side","Decide the first-ball pattern before serving; recover to a balanced ready position.","Count points where the serve and first groundstroke both meet the target."),
("Pressure serving","You must make two serves in a row to win each round.","5 rounds; restart after a double fault","Keep the same pre-serve routine and toss tempo under pressure.","Record double faults and successful pressure sequences.")],
"Return of serve": [
("Split timing and compact block","Partner serves at moderate pace. Start near your normal return position.","3 sets of 8 returns from each side","Split as the server contacts the ball; shorten the backswing and meet the ball in front.","Count returns landing in a large crosscourt target."),
("Return depth challenge","Return serves toward a deep middle lane before adding direction.","20 returns, alternating deuce and ad sides","Prioritize depth and neutralizing the serve over hitting a winner.","Count deep returns that land in court."),
("Randomized return plus one","Server varies body, wide, and T locations. Play out the return and next ball.","4 × 5 points","Read the toss and contact, recover after the return, and expect the next shot.","Track neutral returns and points where you recover for ball two.")],
"Volley and transition": [
("Move-through volley blocks","Partner feeds controlled volleys from the service line. Start balanced and move forward through contact.","3 sets of 10 forehand and 10 backhand volleys","Use a compact punch, stable racket face, and step through the ball.","Count controlled volleys landing beyond the service line."),
("Approach plus first volley","Feed a short ball; hit a controlled approach, split-step, then play the first volley.","4 × 5 sequences from both sides","Approach behind the ball and split-step as the opponent contacts the reply.","Count sequences where the first volley is balanced and lands in court."),
("First-volley placement game","Play points starting with an approach shot. Feeder tries to pass; attacker targets a deep or open volley.","3 × 5 points","Prefer a volley away from the opponent rather than swinging harder.","Record points where the first volley creates a manageable next ball.")],
"Rally tolerance": [
("Cooperative rally build","Crosscourt rally at controlled pace. Increase the target length gradually.","5 attempts each to reach 10, then 15 consecutive balls","Use safe height and spin; reset your feet before every contact.","Longest rally and the most common error pattern."),
("Deep-middle pressure","Both players aim deep through the middle, reducing angle risk while extending the rally.","4 × 2-minute rounds; 60 seconds rest","Build patiently and keep your recovery position between shots.","Count rallies reaching 6+ balls without a forced direction change."),
("Change-direction decision","Rally crosscourt until a short ball appears; then choose a safe change of direction.","4 × 5 point starts","Change direction only when balanced and sufficiently inside the baseline.","Review whether the change was made from a balanced position.")],
"Match patterns and decision-making": [
("Two-ball pattern rehearsal","Choose a serve or return pattern and rehearse the next shot to a large target.","5 rounds of 4 repetitions from each side","Commit to a high-percentage pattern and recover for the reply.","Count completed patterns rather than winners."),
("Neutral-to-offense recognition","Feeder alternates deep neutral balls and short attackable balls.","4 × 6 feeds","Stay neutral when stretched; attack only when balanced and court position supports it.","Record correct attack/neutral choices separately from execution."),
("Scoreboard pressure points","Play short games starting at 30–30 or deuce. Use a preselected pattern.","3 mini-games from each side","Keep the same routine and decision process at important points.","After each point, note the pattern and whether it matched the situation.")]
}

def _number(value: Any):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None

def build_match_brief(summary: dict, tracks: pd.DataFrame | None, player_track_id: str | None):
    """Return measured clip/player context and explicit evidence limitations."""
    summary = summary or {}
    availability = _number(summary.get("ball_observation_availability", summary.get("ball_detection_rate")))
    analysis_fps, source_fps = _number(summary.get("analysis_fps")), _number(summary.get("source_fps"))
    analyzed = int(summary.get("analyzed_frames") or 0)
    events = int(summary.get("candidate_shot_events") or 0)
    changes = int(summary.get("trajectory_change_candidates") or 0)
    player_rows = pd.DataFrame()
    if tracks is not None and not tracks.empty and {"object_type", "track_id"}.issubset(tracks.columns) and player_track_id is not None:
        player_rows = tracks[(tracks.object_type.astype(str) == "player") & (tracks.track_id.astype(str) == str(player_track_id))]
    movement = next((row for row in (summary.get("player_movement") or []) if str(row.get("track_id")) == str(player_track_id)), None)
    warnings = []
    if availability is None:
        warnings.append("Ball-observation availability is missing; ball-based feedback is withheld.")
    elif availability < .35:
        warnings.append("Ball visibility was low. Treat ball paths and event candidates as incomplete; improve camera framing or try the tennis-specific detector.")
    elif availability < .70:
        warnings.append("Ball visibility was mixed. Review the replay before treating a contact or trajectory change as real.")
    if analysis_fps is not None and source_fps and analysis_fps < min(source_fps, 20) * .65:
        warnings.append("The clip was sampled well below its source frame rate; fast exchanges may be missed between analyzed frames.")
    if analyzed < 30:
        warnings.append("This is a short sample. Use it to check the workflow, not to infer match-level habits.")
    if player_track_id is None:
        warnings.append("Choose your player track before interpreting player movement.")
    elif len(player_rows) < 20:
        warnings.append("Fewer than 20 player-position samples were found. Movement metrics are too sparse for confident development conclusions.")
    if movement is None:
        warnings.append("No court-plane movement summary is available for this player. Recheck court calibration and player tracking.")
    if events:
        warnings.append(f"{events} contact candidates were generated. They are proximity-based suggestions, not confirmed strokes; review them before labeling technique or decision quality.")
    if changes:
        warnings.append(f"{changes} ball-path changes were flagged; these may be contacts, bounces, occlusions, or tracking errors.")
    quality = summary.get("capture_quality") or {}
    warnings.extend(str(w) for w in quality.get("warnings", [])[:3])
    movement_stats = {}
    if movement:
        for key in ("position_samples","tracked_duration_s","distance_m","distance_m_per_min","median_speed_mps","peak_speed_mps","coverage_area_m2","coverage_pct_of_singles_court","lateral_range_m","depth_range_m","near_half_occupancy_pct","far_half_occupancy_pct"):
            movement_stats[key] = movement.get(key)
    return {
        "player_track_id": player_track_id, "player_position_samples": int(len(player_rows)),
        "ball_observation_availability": availability, "analysis_fps": analysis_fps,
        "source_fps": source_fps, "analyzed_frames": analyzed,
        "candidate_shot_events": events, "trajectory_change_candidates": changes,
        "movement": movement_stats, "warnings": warnings,
        "is_low_evidence": len(warnings) >= 3 or player_track_id is None,
    }

def build_training_plan(focus: str, *, sessions_per_week: int = 3, session_minutes: int = 60, experience_level: str = "Intermediate", athlete_goal: str = ""):
    """Create a progressive 2–4 session/week plan with timed, measurable drills."""
    if focus not in _DRILLS:
        raise ValueError(f"Choose a focus from: {', '.join(FOCUS_AREAS)}.")
    if not isinstance(sessions_per_week, int) or isinstance(sessions_per_week, bool) or sessions_per_week not in (2,3,4):
        raise ValueError("Sessions per week must be 2, 3, or 4.")
    if session_minutes not in DURATIONS:
        raise ValueError(f"Session length must be one of {DURATIONS}.")
    if experience_level not in LEVELS:
        raise ValueError(f"Experience level must be one of: {', '.join(LEVELS)}.")
    warmup = 8
    active = session_minutes - warmup
    allocation = [int(round(active*.42)), int(round(active*.34))]
    allocation.append(active-sum(allocation))
    if allocation[-1] < 5:
        allocation[1] -= 5-allocation[-1]
        allocation[2] = 5
    progressions = [
        ("Build the pattern","Learn the movement or shot pattern with controlled feeds."),
        ("Add variation","Change feed location and target while keeping the same technical cue."),
        ("Transfer to points","Add scoring pressure and use the pattern against a live reply."),
        ("Test and review","Use randomized feeds and record the same success metric."),
    ]
    pace = {
        "Beginner": ["comfortable","controlled","moderate","moderate"],
        "Intermediate": ["controlled","moderate","match-like","match-like"],
        "Advanced": ["high-quality repetitions","variable","match-like pressure","randomized pressure"],
    }[experience_level]
    sessions = []
    for i in range(sessions_per_week):
        title, emphasis = progressions[i]
        drills = [
            {"name": name, "setup": setup, "dose": dose, "cue": cue, "success": success,
             "minutes": allocation[j], "intensity": pace[i]}
            for j, (name,setup,dose,cue,success) in enumerate(_DRILLS[focus])
        ]
        sessions.append({
            "number": i+1, "title": f"Session {i+1} · {title}", "emphasis": emphasis,
            "warmup": {"name":"Dynamic warm-up and movement preparation","minutes":warmup,
                       "dose":"Easy jog or skips, dynamic mobility, then 2 minutes of progressive split-step and shadow swings.",
                       "cue":"Build intensity gradually; finish warm, not tired.",
                       "success":"Move comfortably in all directions before starting high-intensity work."},
            "drills": drills,
        })
    return {"focus":focus,"sessions_per_week":sessions_per_week,"session_minutes":session_minutes,
            "experience_level":experience_level,"athlete_goal":str(athlete_goal or "").strip()[:240],
            "sessions":sessions,
            "safety_note":"Warm up progressively, take recovery breaks, and stop if you feel sharp pain. Adjust volume to your current training load and recovery."}

def training_plan_markdown(plan: dict, athlete_name: str = "Player"):
    """Export a generated weekly plan as a Markdown handout."""
    lines = [f"# RallyIQ Coach · {plan['focus']}","",f"**Athlete:** {athlete_name}",
             f"**Plan:** {plan['sessions_per_week']} sessions/week · {plan['session_minutes']} minutes/session · {plan['experience_level']}"]
    if plan.get("athlete_goal"):
        lines += ["",f"**Goal:** {plan['athlete_goal']}"]
    lines += ["","## Weekly sessions"]
    for session in plan["sessions"]:
        lines += ["",f"### {session['title']}",session["emphasis"],"",
                  f"**Warm-up · {session['warmup']['minutes']} min**",session["warmup"]["dose"],
                  f"- Cue: {session['warmup']['cue']}",f"- Track: {session['warmup']['success']}"]
        for drill in session["drills"]:
            lines += ["",f"**{drill['name']} · {drill['minutes']} min**",drill["setup"],
                      f"- Dose: {drill['dose']}",f"- Cue: {drill['cue']}",f"- Track: {drill['success']}"]
    lines += ["","## Recovery and progression",plan["safety_note"],
              "Repeat the same success metric each week. Increase difficulty only when the current target is repeatable.",
              "","RallyIQ Coach uses rules-based practice templates in this prototype. Video-derived metrics are descriptive; this plan is a training aid, not a diagnosis or a substitute for an in-person coach."]
    return "\n".join(lines)+"\n"
