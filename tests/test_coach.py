import unittest
import pandas as pd
from rallyiq.coach import FOCUS_AREAS, build_match_brief, build_training_plan, training_plan_markdown

class CoachTests(unittest.TestCase):
    def test_plan_duration_and_session_count(self):
        plan=build_training_plan("Footwork and recovery",sessions_per_week=3,session_minutes=45)
        self.assertEqual(len(plan["sessions"]),3)
        for session in plan["sessions"]:
            self.assertEqual(session["warmup"]["minutes"]+sum(d["minutes"] for d in session["drills"]),45)
    def test_progression_moves_from_controlled_work_to_point_transfer(self):
        plan=build_training_plan("Forehand consistency",sessions_per_week=4,session_minutes=60,experience_level="Advanced")
        self.assertIn("controlled feeds",plan["sessions"][0]["emphasis"])
        self.assertIn("live reply",plan["sessions"][2]["emphasis"])
        self.assertIn("randomized feeds",plan["sessions"][3]["emphasis"])
    def test_all_focus_areas_have_three_complete_drills(self):
        for focus in FOCUS_AREAS:
            with self.subTest(focus=focus):
                drills=build_training_plan(focus,sessions_per_week=2,session_minutes=30)["sessions"][0]["drills"]
                self.assertEqual(len(drills),3)
                for key in ("name","setup","dose","cue","success","minutes"): self.assertTrue(all(d[key] for d in drills))
    def test_invalid_plan_inputs_are_rejected(self):
        for kwargs in ({"focus":"Win every match"},{"focus":"Serve and first ball","sessions_per_week":1},{"focus":"Serve and first ball","session_minutes":40},{"focus":"Serve and first ball","experience_level":"Pro"}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError): build_training_plan(**kwargs)
    def test_match_brief_reports_selected_player_data_and_caveats(self):
        summary={"analyzed_frames":100,"source_fps":30,"analysis_fps":15,"ball_observation_availability":.8,
                 "candidate_shot_events":5,"trajectory_change_candidates":2,
                 "player_movement":[{"track_id":"player_1","position_samples":55,"tracked_duration_s":4.0,"distance_m":11.5}]}
        tracks=pd.DataFrame({"object_type":["player"]*55+["ball"],"track_id":["player_1"]*55+["ball"]})
        brief=build_match_brief(summary,tracks,"player_1")
        self.assertEqual(brief["player_position_samples"],55)
        self.assertEqual(brief["movement"]["distance_m"],11.5)
        self.assertTrue(any("not confirmed strokes" in w for w in brief["warnings"]))
    def test_low_evidence_is_explicit_and_no_missing_metric_is_fabricated(self):
        brief=build_match_brief({"analyzed_frames":10,"ball_observation_availability":.2},pd.DataFrame(columns=["object_type","track_id"]),None)
        self.assertTrue(brief["is_low_evidence"])
        self.assertIsNone(brief["movement"].get("distance_m"))
        self.assertTrue(any("Ball visibility was low" in w for w in brief["warnings"]))
        self.assertTrue(any("Choose your player track" in w for w in brief["warnings"]))
    def test_markdown_export_contains_goal_drills_and_safety(self):
        plan=build_training_plan("Return of serve",sessions_per_week=2,session_minutes=30,athlete_goal="Improve deep crosscourt returns")
        text=training_plan_markdown(plan)
        self.assertIn("Improve deep crosscourt returns",text)
        self.assertIn("Split timing and compact block",text)
        self.assertIn("stop if you feel sharp pain",text)
        self.assertIn("rules-based practice templates",text)
    def test_goal_length_is_bounded(self):
        self.assertEqual(len(build_training_plan("Rally tolerance",athlete_goal="x"*400)["athlete_goal"]),240)

if __name__=="__main__": unittest.main()
