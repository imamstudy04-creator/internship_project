from pathlib import Path
import json
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory
from chatbot_engine import reply
from train_minimal_model import FEATURES as MINIMAL_FEATURES
from chatbot.visualization_handler import build_personal_dashboard, build_visualization, detect_visualization

ROOT=Path(__file__).resolve().parent
app=Flask(__name__)
MODEL_PATH=ROOT/"models"/"best_model_pipeline.pkl"
METRICS_PATH=ROOT/"models"/"model_metrics.json"
model=joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
metrics=json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else None
MINIMAL_MODEL_PATH=ROOT/"models"/"minimal_input_model.pkl"
MINIMAL_METRICS_PATH=ROOT/"models"/"minimal_model_metrics.json"
minimal_model=joblib.load(MINIMAL_MODEL_PATH) if MINIMAL_MODEL_PATH.exists() else None
minimal_metrics=json.loads(MINIMAL_METRICS_PATH.read_text(encoding="utf-8")) if MINIMAL_METRICS_PATH.exists() else None
DATA_PATH=ROOT/"dataset"/"teen_mental_health_dataset.csv"
schema_data=pd.read_csv(DATA_PATH) if DATA_PATH.exists() else None
RANGES={"age":(13,19),"sleep_hours_per_night":(3,12),"sleep_quality_1_to_5":(1,5),"screen_time_hours_per_day":(.5,14),"social_media_hours_per_day":(.1,12),"physical_activity_hours_per_week":(0,16),"academic_stress_1_to_5":(1,5),"study_hours_per_day":(0,10),"school_satisfaction_1_to_5":(1,5),"family_support_1_to_5":(1,5),"friend_support_1_to_5":(1,5),"relationship_stress_1_to_5":(1,5),"self_rated_mood_1_to_10":(1,10),"concentration_level_1_to_5":(1,5),"emotional_regulation_1_to_5":(1,5),"online_pressure_1_to_5":(1,5),"weekend_sleep_difference_hours":(0,4),"daily_outdoor_hours":(0,6),"water_glasses_per_day":(0,12),"help_seeking_comfort_1_to_5":(1,5)}

def validate_answers(data, required):
    if not isinstance(data,dict): return "Answers must be sent as an object."
    missing=[k for k in required if k not in data or data[k] is None or data[k]==""]
    if missing: return "Please complete all assessment fields."
    if schema_data is not None:
        for key in required:
            if key in RANGES:
                try: value=float(data[key])
                except (ValueError,TypeError): return f"{key} must be a number."
                low,high=RANGES[key]
                if not low<=value<=high: return f"{key} is outside the allowed range."
            else:
                if str(data[key]) not in set(schema_data[key].dropna().astype(str).unique()): return f"Choose a valid option for {key}."
    return None

PAGES={"dashboard":"Overview","assessment":"Wellness check-in","model":"Model notes","visualizations":"Visualization center","chat":"Mindful helper","mood":"Mood journal","analytics":"Your insights","habits":"Small habits","simulator":"What-if explorer","stress-relief":"Reset room"}
@app.get("/")
def home(): return render_template("index.html", page="dashboard", title="Overview", pages=PAGES)
@app.get("/<page>")
def page(page):
    if page not in PAGES: return render_template("index.html",page="dashboard",title="Overview",pages=PAGES),404
    return render_template("index.html",page=page,title=PAGES[page],pages=PAGES)

@app.get("/reports/<name>")
def report(name):
    if name not in {"model_comparison.png", "confusion_matrix.png"}: return jsonify(error="Report not found."),404
    return send_from_directory(ROOT/"reports",name)

@app.post("/api/predict")
def predict():
    if model is None: return jsonify(error="The model is not trained yet. Run python train_model.py first."),503
    payload=request.get_json(silent=True)
    if not isinstance(payload,dict): return jsonify(error="Send assessment answers as a JSON object."),400
    required=metrics.get("features",[]) if metrics else []
    invalid=validate_answers(payload,required)
    if invalid: return jsonify(error=invalid),400
    try:
        row=pd.DataFrame([{k:payload[k] for k in required}])
        result=str(model.predict(row)[0]); probs={str(k):float(v) for k,v in zip(model.classes_,model.predict_proba(row)[0])} if hasattr(model,"predict_proba") else {}
        return jsonify(category=result,probabilities=probs,notice="An experimental educational indicator based on synthetic data. It is not a diagnosis." )
    except Exception: return jsonify(error="Some answers could not be processed. Please review the form and try again."),400

@app.post("/api/predict-minimal")
def predict_minimal():
    if minimal_model is None:return jsonify(error="The minimal-input model is not trained yet. Run python train_minimal_model.py first."),503
    payload=request.get_json(silent=True)
    invalid=validate_answers(payload,MINIMAL_FEATURES)
    if invalid:return jsonify(error=invalid),400
    try:
        frame=pd.DataFrame([{k:payload[k] for k in MINIMAL_FEATURES}])
        category=str(minimal_model.predict(frame)[0]); probs={str(k):float(v) for k,v in zip(minimal_model.classes_,minimal_model.predict_proba(frame)[0])}
        suggestions=[]
        if float(payload["sleep_hours_per_night"])<7:suggestions.append("Consider a steady wind-down routine and a sleep schedule that fits your needs.")
        if float(payload["screen_time_hours_per_day"])>7:suggestions.append("A short screen-free pause between activities may feel refreshing.")
        if float(payload["physical_activity_hours_per_week"])<2:suggestions.append("If it feels comfortable, add a brief walk or stretch to your week.")
        if int(payload["academic_stress_1_to_5"])>=4:suggestions.append("Try splitting schoolwork into one small, manageable next step.")
        if payload["anxiety_frequency"] in ("Often","Sometimes"):suggestions.append("You could try the Reset room or talk with a trusted person.")
        return jsonify(category=category,probabilities=probs,suggestions=suggestions[:4],notice="An experimental educational indicator trained on synthetic records. It is not a diagnosis or clinical assessment.")
    except Exception:return jsonify(error="Some answers could not be processed."),400
@app.post("/api/simulate")
def simulate():
    if minimal_model is None: return jsonify(error="Minimal-input model not trained. Run python train_minimal_model.py."),503
    data=request.get_json(silent=True) or {}; current=data.get("current"); changed=data.get("changed")
    if not isinstance(current,dict) or not isinstance(changed,dict): return jsonify(error="Current and changed answer sets are required."),400
    required=MINIMAL_FEATURES; out=[]
    try:
        for row in (current,changed):
            invalid=validate_answers(row,required)
            if invalid: return jsonify(error="Complete the check-in before comparing scenarios."),400
            frame=pd.DataFrame([{k:row[k] for k in required}]); probs=minimal_model.predict_proba(frame)[0]
            out.append({"category":str(minimal_model.predict(frame)[0]),"probabilities":{str(k):float(v) for k,v in zip(minimal_model.classes_,probs)}})
        return jsonify(current=out[0],hypothetical=out[1],notice="Shows how the minimal-input model responds to a hypothetical input change; it does not show cause and effect.")
    except Exception: return jsonify(error="Could not compare those answers."),400
@app.post("/api/chat")
def chat():
    data=request.get_json(silent=True) or {}; message=str(data.get("message", "")).strip()
    if not message or len(message)>1000: return jsonify(error="Enter a message under 1,000 characters."),400
    # A safety response takes priority over chart intent.
    standard=reply(message)
    if standard["intent"]=="urgent_support":return jsonify(standard)
    topic=detect_visualization(message)
    if topic:
        chart=build_visualization(topic,data.get("personal_data",{}))
        return jsonify(intent="visualization",reply=(chart.get("message") if chart.get("empty") else f"Here’s the {chart.get('title','requested')} based on the available records."),chart=chart,topic=topic)
    return jsonify(reply(message))

@app.get("/api/visualizations/<topic>")
def visualization(topic):
    try:return jsonify(build_visualization(topic))
    except (FileNotFoundError,ValueError,KeyError):return jsonify(error="That visualization is not available."),404

@app.post("/api/visualizations")
def personal_visualization():
    data=request.get_json(silent=True) or {}; topic=data.get("topic","")
    if topic=="personal_bundle":return jsonify(build_personal_dashboard(data.get("personal_data",{})))
    if topic not in {"personal_mood","personal_mood_distribution","personal_mood_timeline","personal_habits","personal_resets","personal_checkins","personal_sleep","personal_screen","personal_activity","personal_stress","personal_support","personal_mood_score","personal_anxiety"}:return jsonify(error="That personal chart is not supported."),400
    # Personal chart payload is transient: it is never written to disk or retained in a session.
    return jsonify(build_visualization(topic,data.get("personal_data",{})))
@app.post("/api/recommendations")
def recommendations():
    data=request.get_json(silent=True) or {}; rec=[]
    def add(cond,title,why,action):
        if cond: rec.append({"title":title,"why":why,"action":action})
    try:
        add(float(data.get("sleep_hours_per_night",8))<7,"Protect a steady sleep window","Your check-in noted shorter sleep.","Choose a wind-down time and keep it gently consistent.")
        add(float(data.get("screen_time_hours_per_day",4))>7,"Add a screen pause","Your screen time is on the higher side of your range.","Take a short screen-free break between activities.")
        add(float(data.get("physical_activity_hours_per_week",3))<2,"Get a little movement","You reported little weekly movement.","Try a brief walk or stretch that feels comfortable.")
        add(int(data.get("academic_stress_1_to_5",2))>=4,"Break study into smaller pieces","Academic stress was rated high in this check-in.","Pick one 15-minute task, then pause.")
        add(data.get("relaxation_frequency") in ("Never","1_2_times_week"),"Make room for a reset","You reported infrequent relaxation.","Try the breathing or grounding activity in Reset room.")
        add(data.get("social_isolation_frequency")=="Often","Reach toward connection","You reported often feeling isolated.","Consider checking in with someone you trust.")
    except (ValueError,TypeError): return jsonify(error="Review the submitted answers."),400
    return jsonify(recommendations=rec)
@app.get("/api/model-info")
def model_info(): return jsonify(metrics or {"available":False,"message":"Train the model to view its evaluation."})
if __name__=="__main__": app.run(debug=True,port=5000)
