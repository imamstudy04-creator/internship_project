import unittest
import pandas as pd

from app import app, minimal_model
from train_minimal_model import FEATURES


class MinimalPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client=app.test_client()
        cls.sample=pd.read_csv("dataset/teen_mental_health_dataset.csv").iloc[0]
        cls.base={key:cls.sample[key].item() if hasattr(cls.sample[key],"item") else cls.sample[key] for key in FEATURES}

    def test_saved_pipeline_loads_without_training(self):
        self.assertIsNotNone(minimal_model)
        self.assertEqual(list(minimal_model.feature_names_in_),FEATURES)

    def test_unseen_and_multiple_combinations_predict(self):
        self.assertEqual(len(FEATURES),10)
        first=self.client.post("/api/predict-minimal",json=self.base)
        changed=dict(self.base,age=19,sleep_hours_per_night=9.5,sleep_quality_1_to_5=5,screen_time_hours_per_day=2.5,
                     physical_activity_hours_per_week=8,academic_stress_1_to_5=1,family_support_1_to_5=5,
                     friend_support_1_to_5=5,anxiety_frequency="Never",self_rated_mood_1_to_10=9)
        second=self.client.post("/api/predict-minimal",json=changed)
        for response in (first,second):
            self.assertEqual(response.status_code,200)
            self.assertIn(response.json["category"],["Lower","Elevated","Higher"])
            self.assertEqual(set(response.json["probabilities"]),set(minimal_model.classes_))
            self.assertIn("notice",response.json)

    def test_invalid_and_missing_inputs(self):
        missing=self.client.post("/api/predict-minimal",json={"age":16})
        invalid=self.client.post("/api/predict-minimal",json=dict(self.base,age=99))
        invalid_category=self.client.post("/api/predict-minimal",json=dict(self.base,anxiety_frequency="Always"))
        self.assertEqual(missing.status_code,400)
        self.assertEqual(invalid.status_code,400)
        self.assertEqual(invalid_category.status_code,400)

    def test_minimal_model_what_if_uses_exact_ten_features(self):
        changed=dict(self.base,sleep_hours_per_night=9)
        response=self.client.post("/api/simulate",json={"current":self.base,"changed":changed})
        self.assertEqual(response.status_code,200)
        self.assertIn("hypothetical",response.json)


if __name__=="__main__":unittest.main()
