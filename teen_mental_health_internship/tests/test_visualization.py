import unittest

from app import app
from chatbot.visualization_handler import build_visualization, detect_visualization


class VisualizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.client=app.test_client()

    def test_visual_request_intents(self):
        self.assertEqual(detect_visualization("Show me the dataset overview"),"overview")
        self.assertEqual(detect_visualization("Compare academic stress and wellness risk"),"academic_stress")
        self.assertEqual(detect_visualization("Show the relationship between screen time and sleep"),"sleep_screen_scatter")
        self.assertEqual(detect_visualization("Which features are important in my model?"),"feature_importance")
        self.assertEqual(detect_visualization("Show my mood history"),"personal_mood")
        self.assertEqual(detect_visualization("Show my moods by day"),"personal_mood_timeline")
        self.assertEqual(detect_visualization("Show my sleep history"),"personal_sleep")
        self.assertEqual(detect_visualization("Show my screen-time history"),"personal_screen")
        self.assertTrue(detect_visualization("Compare screen time and anxiety frequency").startswith("compare:"))

    def test_dataset_and_model_chart_data(self):
        for topic in ("overview","risk_distribution","sleep_analysis","academic_stress","support_comparison","model_performance","confusion_matrix","feature_importance"):
            chart=build_visualization(topic)
            self.assertIn("title",chart)
            self.assertTrue(chart.get("datasets") or chart.get("overview") or chart.get("matrix"))
        response=self.client.get("/api/visualizations/overview")
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json["overview"]["rows"],2500)

    def test_personal_charts_use_actual_payload_and_empty_states(self):
        self.assertTrue(build_visualization("personal_mood",{"moods":[]})["empty"])
        data={"moods":[{"mood":"Happy","date":"2026-11-09"}],"habits":[{"id":"walk"}],"breaths":[{"minutes":1}],"grounds":[]}
        mood=build_visualization("personal_mood",data)
        self.assertEqual(mood["datasets"][0]["data"],[1])
        response=self.client.post("/api/visualizations",json={"topic":"personal_habits","personal_data":data})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json["datasets"][0]["data"],[1])

    def test_personal_eda_uses_saved_moods_and_assessment_values(self):
        data={"moods":[{"mood":"Happy","date":"2026-11-08"},{"mood":"Tired","date":"2026-11-09"}],
              "assessments":[{"date":"2026-11-09","category":"Elevated","answers":{"sleep_hours_per_night":6.5,"screen_time_hours_per_day":7.0,"physical_activity_hours_per_week":2.0,"academic_stress_1_to_5":4,"family_support_1_to_5":3,"friend_support_1_to_5":4,"self_rated_mood_1_to_10":5,"anxiety_frequency":"Sometimes"}}],
              "habits":[],"breaths":[],"grounds":[]}
        response=self.client.post("/api/visualizations",json={"topic":"personal_bundle","personal_data":data})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json["personal_mood"]["datasets"][0]["data"],[1,1])
        self.assertEqual(response.json["personal_sleep"]["datasets"][0]["data"],[6.5])
        self.assertIn("datasets",response.json["personal_checkins"])

    def test_chatbot_returns_chart_and_keeps_crisis_priority(self):
        chart=self.client.post("/api/chat",json={"message":"Show sleep analysis"})
        self.assertEqual(chart.status_code,200)
        self.assertEqual(chart.json["intent"],"visualization")
        self.assertIn("datasets",chart.json["chart"])
        personal=self.client.post("/api/chat",json={"message":"Show my sleep history","personal_data":{"assessments":[{"date":"2026-11-09","category":"Lower","answers":{"sleep_hours_per_night":7.5}}]}})
        self.assertEqual(personal.json["topic"],"personal_sleep")
        self.assertEqual(personal.json["chart"]["datasets"][0]["data"],[7.5])
        crisis=self.client.post("/api/chat",json={"message":"I want to hurt myself, show a chart"})
        self.assertEqual(crisis.json["intent"],"urgent_support")


if __name__=="__main__":unittest.main()
