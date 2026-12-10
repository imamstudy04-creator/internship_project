# MindNest · Teen Wellness Companion

An educational Flask project for everyday mood reflection, self-care activities, habit ideas, and an experimental ML indicator. It is not a diagnostic or clinical tool.

## Run locally

From this folder, use a Python 3.10+ environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
python train_minimal_model.py
python app.py
```

Open <http://127.0.0.1:5000>. `train_model.py` compares Logistic Regression, Decision Tree, and Random Forest with stratified train/test and five-fold macro-F1 evaluation for the original full-input model. `train_minimal_model.py` trains a separate pipeline using exactly ten check-in features. Run both scripts once before starting Flask. Flask loads the saved pipelines when the app starts; it does not retrain during predictions.

## Project map

- `app.py`: Flask page routes, JSON endpoints, input validation, and model loading.
- `train_model.py`: preprocessing pipeline, model comparison, metrics, confusion matrix, and feature importance.
- `train_minimal_model.py`: separate ten-input pipeline and its held-out/cross-validation metrics.
- `chatbot_engine.py`: small local rule-based reply engine and urgent-support path.
- `chatbot/visualization_handler.py`: chart-intent recognition and chart-ready data built from the CSV or transient LocalStorage payloads.
- `dataset/`: supplied synthetic CSV and data dictionary.
- `models/`: saved full and minimal Scikit-learn pipelines, evaluation JSON, and feature importance.
- `reports/`: model comparison and confusion matrix figures.
- `templates/index.html`, `static/css/style.css`, `static/js/`: responsive pages, styling, and interactive modules.

## Modules

The sidebar links to Dashboard, Wellness check-in, Model notes, Visualization center, Mindful helper, Mood journal, Your insights, Small habits, What-if explorer, and Reset room. The check-in uses only age, sleep hours, sleep quality, screen time, physical activity, academic stress, family support, friend support, anxiety frequency, and self-rated mood. Model notes shows the original full model evaluation; the Visualization center charts dataset metrics and the distinct minimal model evaluation. Click a chart bar, point, category, or confusion-matrix cell to see its exact value and context. The Visualization Center opens with a multi-chart dataset overview and offers lifestyle, risk, model, and personal-data chart sets; the personal charts respond to the user’s saved mood and check-in values and show honest empty states when there is no history. Each chart can be clicked for details. The chatbot can create the same charts in the conversation and includes suggested questions for common chart requests. The What-if tool uses the saved minimal model. The Reset room contains only the breathing bubble and 5-4-3-2-1 activity. Mood records, assessments, habit completions, and reset counts use browser LocalStorage. Those records remain in the current browser and do not sync across devices. Chat messages are held only in page memory and are not persisted.

## API

- `POST /api/predict` — validate a full check-in and return a category and model scores.
- `POST /api/predict-minimal` — validate the ten check-in inputs and return an educational model output.
- `POST /api/simulate` — compare current and hypothetical check-in rows.
- `POST /api/chat` — return a local rule-based response.
- `POST /api/recommendations` — return suggestions based on supplied answers.
- `GET /api/visualizations/<topic>` — return data/model chart JSON; `POST /api/visualizations` returns a personal chart from a transient browser payload.
- `GET /api/model-info` — return model evaluation metadata.

Run the included verification suite with `python -m unittest discover -s tests -v`.

## Model limitations and privacy

The provided 2,500-row dataset is synthetic and its labels are artificially derived survey-pattern categories. The model excludes `record_id` and does not include the target as an input. Strong associations between survey inputs and labels are expected from how synthetic labels are constructed; the metrics and feature importance are therefore a leakage/label-construction warning, not evidence of predictive validity. The selected Logistic Regression achieved held-out macro F1 of **0.741** on a stratified split. This result cannot be generalized to real teenagers, and model scores are not health probabilities. The assessment is optional and offers “Prefer not to say” for sensitive categorical answers.

The app does not send journal data to Flask. The model is local; chatbot text is sent to the local Flask endpoint for rule matching and is not stored. Fonts and Chart.js/Lucide assets are loaded from public CDNs, so internet access is needed for those visual assets; core pages and model logic run locally.
