"""Build chart-ready JSON from the supplied synthetic records and browser-only data."""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"dataset"/"teen_mental_health_dataset.csv"
MODEL_METRICS=ROOT/"models"/"model_metrics.json"
MINIMAL_METRICS=ROOT/"models"/"minimal_model_metrics.json"
FULL_FEATURES={"sleep":"sleep_hours_per_night","sleep hours":"sleep_hours_per_night","sleep analysis":"sleep_hours_per_night","screen time":"screen_time_hours_per_day","screentime":"screen_time_hours_per_day","academic stress":"academic_stress_1_to_5","physical activity":"physical_activity_hours_per_week","family support":"family_support_1_to_5","friend support":"friend_support_1_to_5","anxiety frequency":"anxiety_frequency","mood analysis":"self_rated_mood_1_to_10"}
COMPARISON_FIELDS={"age":"age","sleep":"sleep_hours_per_night","sleep hours":"sleep_hours_per_night","sleep quality":"sleep_quality_1_to_5","screen time":"screen_time_hours_per_day","social media":"social_media_hours_per_day","physical activity":"physical_activity_hours_per_week","academic stress":"academic_stress_1_to_5","family support":"family_support_1_to_5","friend support":"friend_support_1_to_5","anxiety frequency":"anxiety_frequency","self-rated mood":"self_rated_mood_1_to_10","mood":"self_rated_mood_1_to_10","wellness risk":"wellness_risk_category","risk category":"wellness_risk_category","diet quality":"diet_quality","school satisfaction":"school_satisfaction_1_to_5"}
TOPICS={
 "overview":["dataset overview","overview","dataset summary","show dataset"],
 "risk_distribution":["risk distribution","wellness risk","risk category","risk categories"],
 "sleep_analysis":["sleep","sleep hours"],"screen_analysis":["screen time","screen-time","screentime"],
 "academic_stress":["academic stress","exam stress"],"activity_analysis":["physical activity","activity analysis","exercise"],
 "support_comparison":["support comparison","family and friend","family vs friend","friend and family"],
 "anxiety_analysis":["anxiety frequency","anxiety analysis","anxious feelings"],"mood_analysis":["mood analysis","self-rated mood","mood score"],
 "feature_importance":["feature importance","important features","important in my model"],"model_performance":["model performance","model comparison","performance chart","model analytics"],
 "confusion_matrix":["confusion matrix"],"sleep_screen_scatter":["screen time and sleep","screen time vs sleep","relationship between screen","compare two","compare ","versus"," vs "],
 "personal_mood":["my mood","mood history","weekly mood","my weekly mood"],"personal_mood_timeline":["mood by day","mood timeline"],"personal_checkins":["my check-in","my check in","check-in history","my assessment history"],"personal_sleep":["my sleep history","my sleep check-ins"],"personal_screen":["my screen time history","my screen-time history","my screen check-ins"],"personal_activity":["my activity check-ins","my physical activity history"],"personal_stress":["my academic stress history"],"personal_support":["my support history","my support check-ins"],"personal_mood_score":["my self-rated mood history"],"personal_anxiety":["my anxiety frequency history"],"personal_habits":["habit completion","my habits","habit statistics","habit analysis"],
 "personal_resets":["stress-relief history","stress relief history","breathing session","grounding session","reset history","my activity history","my reset activity","my resets"]}

def _data(): return pd.read_csv(DATA)
def _result(title,chart_type,labels,values,summary,x_label="Category",y_label="Records",series="Count",colors=None):
    return {"title":title,"type":chart_type,"labels":labels,"datasets":[{"label":series,"data":values,"backgroundColor":colors or "#9177e5","borderColor":"#765fc9","borderWidth":1,"borderRadius":5}],
            "x_label":x_label,"y_label":y_label,"summary":summary}
def _bins(series,bins=8):
    counts,edges=np.histogram(series.dropna().astype(float),bins=bins)
    labels=[f"{edges[i]:.1f}–{edges[i+1]:.1f}" for i in range(len(counts))]
    return labels,counts.tolist()
def _user_chart(topic,user):
    user=user if isinstance(user,dict) else {}
    moods=[e for e in user.get("moods",[]) if isinstance(e,dict)]
    assessments=[e for e in user.get("assessments",[]) if isinstance(e,dict) and isinstance(e.get("answers"),dict)]
    palette={"Very Happy":"#e8b083","Happy":"#eba187","Neutral":"#a9a2bd","Sad":"#7193df","Stressed":"#a180e3","Anxious":"#63c8b4","Tired":"#8e9fac"}
    if topic in ("personal_mood","personal_mood_distribution"):
        counts={}
        for entry in moods: counts[entry.get("mood","Unknown")]=counts.get(entry.get("mood","Unknown"),0)+1
        if not counts:return {"empty":True,"title":"Your mood distribution","message":"Log a mood in Mood journal to see your personal mood chart."}
        return _result("Your mood distribution","doughnut",list(counts),list(counts.values()),f"{len(moods)} mood entries saved in this browser. These are personal reflections, not clinical scores.","Mood label","Entries","Entries",[palette.get(k,"#a890e6") for k in counts])
    if topic=="personal_mood_timeline":
        if not moods:return {"empty":True,"title":"Your moods by day","message":"Log a mood in Mood journal to build a history chart."}
        dates=sorted({str(e.get("date","Undated")) for e in moods}); categories=list(palette)
        return {"title":"Your mood labels by day","type":"bar","labels":dates,"datasets":[{"label":m,"data":[sum(1 for e in moods if str(e.get("date","Undated"))==d and e.get("mood")==m) for d in dates],"backgroundColor":palette[m]} for m in categories],"x_label":"Date","y_label":"Mood entries","summary":f"{len(moods)} entries across {len(dates)} dates in this browser. Categories are shown as counts, not mood scores."}
    if topic=="personal_habits":
        entries=[e for e in user.get("habits",[]) if isinstance(e,dict)]
        if not entries:return {"empty":True,"title":"Your habit completions","message":"No habit completions are saved in this browser yet."}
        counts={}
        for e in entries:
            label=str(e.get("id","Habit")).replace("-"," ").title(); counts[label]=counts.get(label,0)+1
        return _result("Your habit completions","bar",list(counts),list(counts.values()),f"{len(entries)} completion records saved locally.","Habit","Completions","Completions")
    if topic=="personal_resets":
        breaths=[e for e in user.get("breaths",[]) if isinstance(e,dict)]; grounds=[e for e in user.get("grounds",[]) if isinstance(e,dict)]; total=len(breaths)+len(grounds)
        if not total:return {"empty":True,"title":"Your reset activity","message":"Complete a breathing or grounding session to see your personal activity chart."}
        return _result("Your reset activity","doughnut",["Breathing","Grounding"],[len(breaths),len(grounds)],f"{total} completed sessions saved locally.","Activity","Sessions","Sessions",["#54c9b0","#9a83e4"])
    if topic.startswith("personal_"):
        if not assessments:return {"empty":True,"title":"Your check-in patterns","message":"Complete a 10-input wellness check-in to build personal assessment charts."}
        records=sorted(assessments,key=lambda e:str(e.get("date","")))
        answers=[e["answers"] for e in records]; dates=[str(e.get("date","Undated")) for e in records]
        if topic=="personal_checkins":
            counts={}
            for e in records: counts[e.get("category","Unknown")]=counts.get(e.get("category","Unknown"),0)+1
            return _result("Your educational check-in categories","doughnut",list(counts),list(counts.values()),f"{len(records)} saved check-ins. Categories are educational model outputs, not diagnoses.","Model category","Check-ins","Check-ins",["#69cbb4","#a890e6","#eba884"])
        fields={"personal_sleep":("sleep_hours_per_night","Sleep hours per night","hours"),"personal_screen":("screen_time_hours_per_day","Screen time per day","hours"),"personal_activity":("physical_activity_hours_per_week","Physical activity per week","hours"),"personal_stress":("academic_stress_1_to_5","Academic stress","rating (1–5)"),"personal_mood_score":("self_rated_mood_1_to_10","Self-rated mood","rating (1–10)")}
        if topic in fields:
            key,label,unit=fields[topic]; values=[a.get(key) for a in answers]
            if not any(v is not None for v in values):return {"empty":True,"title":f"Your {label.lower()} history","message":"This value is not available in your saved check-ins yet."}
            return {"title":f"Your {label.lower()} by check-in","type":"line","labels":dates,"datasets":[{"label":label,"data":values,"borderColor":"#8068d6","backgroundColor":"rgba(128,104,214,.16)","fill":True,"tension":.3}],"x_label":"Check-in date","y_label":unit,"summary":f"Values from {len(records)} saved check-ins in this browser. This is self-reported information, not a clinical measurement."}
        if topic=="personal_support":
            return {"title":"Your reported support by check-in","type":"line","labels":dates,"datasets":[{"label":"Family support (1–5)","data":[a.get("family_support_1_to_5") for a in answers],"borderColor":"#8068d6","backgroundColor":"rgba(128,104,214,.12)"},{"label":"Friend support (1–5)","data":[a.get("friend_support_1_to_5") for a in answers],"borderColor":"#59bca4","backgroundColor":"rgba(89,188,164,.12)"}],"x_label":"Check-in date","y_label":"Self-rated support (1–5)","summary":f"Self-reported values from {len(records)} saved check-ins. These do not measure the quality of a relationship."}
        if topic=="personal_anxiety":
            counts={k:sum(1 for a in answers if a.get("anxiety_frequency")==k) for k in ("Never","Rarely","Sometimes","Often")}
            return _result("Your reported anxiety frequency","bar",list(counts),list(counts.values()),f"Responses from {len(records)} saved check-ins. Not a diagnosis or clinical measure.","Self-reported frequency","Check-ins","Check-ins")
    return {"empty":True,"title":"Personal chart unavailable","message":"Add a mood, habit, activity, or check-in entry to see this chart."}

def build_personal_dashboard(user):
    topics=["personal_mood","personal_mood_timeline","personal_checkins","personal_sleep","personal_screen","personal_activity","personal_stress","personal_support","personal_mood_score","personal_anxiety","personal_habits","personal_resets"]
    return {topic:_user_chart(topic,user or {}) for topic in topics}

def build_visualization(topic,user_data=None):
    """Return actual dataset/model/user values as a JSON-serializable chart card."""
    if topic.startswith("personal_"): return _user_chart(topic,user_data or {})
    df=_data(); target="wellness_risk_category"
    if topic.startswith("compare:"):
        parts=topic.split(":")
        if len(parts)==3 and all(c in df.columns for c in parts[1:]):
            left,right=parts[1:]; a,b=df[left],df[right]
            if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                sample=df[[left,right]].dropna().sample(min(400,len(df[[left,right]].dropna())),random_state=42)
                return {"title":f"{left.replace('_',' ').title()} vs. {right.replace('_',' ').title()}","type":"scatter","labels":[],"datasets":[{"label":"Synthetic records","data":[{"x":round(float(x),2),"y":round(float(y),2)} for x,y in sample.values],"backgroundColor":"rgba(125,100,215,.55)"}],"x_label":left.replace('_',' ').title(),"y_label":right.replace('_',' ').title(),"summary":f"Showing {len(sample)} synthetic records. This is descriptive; correlation does not imply causation."}
            if pd.api.types.is_numeric_dtype(a) != pd.api.types.is_numeric_dtype(b):
                group,measure=(left,right) if pd.api.types.is_numeric_dtype(b) else (right,left)
                means=df.groupby(group,dropna=False)[measure].mean().sort_index()
                return _result(f"Mean {measure.replace('_',' ')} by {group.replace('_',' ')}","bar",[str(x) for x in means.index],means.round(2).tolist(),"Group means from synthetic records; differences do not show cause.",group.replace('_',' ').title(),f"Mean {measure.replace('_',' ')}",f"Mean {measure.replace('_',' ')}")
            table=pd.crosstab(a,b); return {"title":f"{left.replace('_',' ').title()} by {right.replace('_',' ').title()}","type":"bar","labels":[str(x) for x in table.index],"datasets":[{"label":str(c),"data":table[c].tolist(),"backgroundColor":col} for c,col in zip(table.columns,["#70cbb2","#a990e8","#edaf91","#85a4df"])],"x_label":left.replace('_',' ').title(),"y_label":"Records","summary":"Counts across two categorical variables in synthetic records."}
    if topic=="overview":
        numeric=df.select_dtypes(include=np.number); cat=[c for c in df.columns if c not in numeric.columns and c not in ("record_id",target)]
        counts=df[target].value_counts().reindex(["Lower","Elevated","Higher"],fill_value=0)
        chart=_result("Synthetic dataset · wellness category distribution","doughnut",counts.index.tolist(),counts.values.tolist(),
            f"{len(df):,} records · {len(df.columns)} columns · {numeric.shape[1]} numeric columns · {len(cat)} categorical features · {int(df.isna().sum().sum())} missing cells · {int(df.duplicated().sum())} duplicate rows.","Wellness category","Records","Records",["#69cbb4","#a890e6","#eba884"])
        chart["overview"]={"rows":len(df),"columns":len(df.columns),"numeric_columns":numeric.shape[1],"categorical_features":len(cat),"missing_values":int(df.isna().sum().sum()),"duplicates":int(df.duplicated().sum())}; return chart
    if topic=="risk_distribution":
        counts=df[target].value_counts().reindex(["Lower","Elevated","Higher"],fill_value=0); return _result("Synthetic wellness category distribution","doughnut",counts.index.tolist(),counts.values.tolist(),f"{len(df):,} synthetic records. This is the distribution of generated labels, not a population estimate.","Category","Records","Records",["#69cbb4","#a890e6","#eba884"])
    if topic in ("sleep_analysis","screen_analysis","activity_analysis"):
        col={"sleep_analysis":"sleep_hours_per_night","screen_analysis":"screen_time_hours_per_day","activity_analysis":"physical_activity_hours_per_week"}[topic]
        labels,values=_bins(df[col]); name={"sleep_analysis":"Sleep per night","screen_analysis":"Screen time per day","activity_analysis":"Physical activity per week"}[topic]
        return _result(f"Synthetic dataset · {name} distribution","bar",labels,values,f"Mean {df[col].mean():.1f}; median {df[col].median():.1f}; n={df[col].notna().sum():,}. Synthetic survey values.",name+" (hours)","Records","Records")
    if topic=="academic_stress":
        table=pd.crosstab(df["academic_stress_1_to_5"],df[target]).reindex(columns=["Lower","Elevated","Higher"],fill_value=0)
        return {"title":"Academic stress by synthetic category","type":"bar","labels":[str(x) for x in table.index],"datasets":[{"label":c,"data":table[c].tolist(),"backgroundColor":col} for c,col in zip(table.columns,["#70cbb2","#a990e8","#edaf91"])],"x_label":"Academic stress (1–5)","y_label":"Records","summary":"Counts by self-rated academic stress and generated category; association does not imply cause."}
    if topic=="support_comparison":
        table=df.groupby(target)[["family_support_1_to_5","friend_support_1_to_5"]].mean().reindex(["Lower","Elevated","Higher"])
        return {"title":"Average reported support by generated category","type":"bar","labels":table.index.tolist(),"datasets":[{"label":"Family support (1–5)","data":table["family_support_1_to_5"].round(2).tolist(),"backgroundColor":"#9177e5"},{"label":"Friend support (1–5)","data":table["friend_support_1_to_5"].round(2).tolist(),"backgroundColor":"#65c7ad"}],"x_label":"Generated wellness category","y_label":"Mean support rating","summary":"Group averages in this synthetic dataset. Differences are descriptive and do not show cause."}
    if topic=="anxiety_analysis":
        table=pd.crosstab(df["anxiety_frequency"],df[target]).reindex(index=["Never","Rarely","Sometimes","Often"],columns=["Lower","Elevated","Higher"],fill_value=0)
        return {"title":"Anxiety frequency by generated category","type":"bar","labels":table.index.tolist(),"datasets":[{"label":c,"data":table[c].tolist(),"backgroundColor":col} for c,col in zip(table.columns,["#70cbb2","#a990e8","#edaf91"])],"x_label":"Self-reported anxiety frequency","y_label":"Records","summary":"Synthetic survey-pattern counts only; this is not an anxiety measure or diagnosis."}
    if topic=="mood_analysis":
        labels,values=_bins(df["self_rated_mood_1_to_10"],10)
        return _result("Self-rated mood score distribution","bar",labels,values,f"Mean {df.self_rated_mood_1_to_10.mean():.1f}/10 across synthetic records. Not a clinical measurement.","Self-rated mood (1–10)","Records","Records")
    if topic=="sleep_screen_scatter":
        sample=df[["screen_time_hours_per_day","sleep_hours_per_night"]].sample(min(400,len(df)),random_state=42)
        return {"title":"Screen time and sleep in synthetic records","type":"scatter","labels":[],"datasets":[{"label":"Respondent record","data":[{"x":round(float(x),2),"y":round(float(y),2)} for x,y in sample.values],"backgroundColor":"rgba(125,100,215,.55)"}],"x_label":"Screen time per day (hours)","y_label":"Sleep per night (hours)","summary":f"Showing a reproducible sample of {len(sample)} of {len(df):,} synthetic records. Association is not causation."}
    if topic in ("feature_importance","model_performance","confusion_matrix"):
        metric_file=MINIMAL_METRICS if MINIMAL_METRICS.exists() else MODEL_METRICS
        metrics=json.loads(metric_file.read_text(encoding="utf-8")) if metric_file.exists() else {}
        if topic=="feature_importance":
            importance_path=ROOT/"models"/("minimal_feature_importance.json" if MINIMAL_METRICS.exists() else "feature_importance.json")
            rows=json.loads(importance_path.read_text(encoding="utf-8")) if importance_path.exists() else []
            return _result("Model feature importance (relative)","bar",[x["feature"] for x in rows[:12]][::-1],[round(x["importance"],4) for x in rows[:12]][::-1],"Importance summarizes model coefficients or tree splits; it is not causal importance.","Relative importance","Score","Relative importance")
        results=metrics.get("models",{})
        if topic=="model_performance":
            names=list(results)
            metric_names=[("Accuracy","accuracy","#9177e5"),("Macro precision","precision_macro","#65c7ad"),("Macro recall","recall_macro","#edaf91"),("Macro F1","f1_macro","#8799df")]
            return {"title":"Model comparison · held-out metrics","type":"bar","labels":names,"datasets":[{"label":label,"data":[round(results[n][key],4) for n in names],"backgroundColor":color} for label,key,color in metric_names],"x_label":"Model","y_label":"Score (0–1)","summary":f"Models are compared on synthetic labels. Selected: {metrics.get('best_model','Unavailable')}; {metrics.get('synthetic_data_notice','')}"}
        cm=metrics.get("confusion_matrix",{}); matrix=cm.get("matrix",[]); labels=cm.get("labels",[])
        return {"title":"Confusion matrix · held-out synthetic records","type":"heatmap","labels":labels,"matrix":matrix,"x_label":"Predicted class","y_label":"Actual class","summary":"Rows are actual labels; columns are predicted labels. Click any cell to inspect its count."}
    if topic in FULL_FEATURES:
        return build_visualization({"sleep_hours_per_night":"sleep_analysis","screen_time_hours_per_day":"screen_analysis","academic_stress_1_to_5":"academic_stress","physical_activity_hours_per_week":"activity_analysis","family_support_1_to_5":"support_comparison","friend_support_1_to_5":"support_comparison","anxiety_frequency":"anxiety_analysis","self_rated_mood_1_to_10":"mood_analysis"}.get(topic,topic))
    return {"empty":True,"title":"No matching visualization","message":"Try asking for sleep, screen time, academic stress, physical activity, support, anxiety, mood, model performance, or your personal history."}

def detect_visualization(message):
    text=(message or "").lower()
    visual_words=("show","visual","chart","graph","plot","analy","compare","confusion","feature importance","dataset overview","my mood","my habit","important in my model","features are important")
    if not any(word in text for word in visual_words): return None
    if any(x in text for x in ("mood by day","moods by day","mood timeline")):return "personal_mood_timeline"
    if "my sleep" in text:return "personal_sleep"
    if "my screen" in text:return "personal_screen"
    if "my check-in" in text or "my check in" in text or "my assessment" in text:return "personal_checkins"
    if "my academic stress" in text:return "personal_stress"
    if "my support" in text:return "personal_support"
    if "screen time" in text and "sleep" in text:return "sleep_screen_scatter"
    if "academic stress" in text and any(x in text for x in ("risk","wellness category")):return "academic_stress"
    if "family" in text and "friend" in text:return "support_comparison"
    if any(x in text for x in ("compare","relationship between"," versus "," vs ")):
        matches=[]
        for phrase,column in sorted(COMPARISON_FIELDS.items(),key=lambda item:-len(item[0])):
            if phrase in text and column not in matches:matches.append(column)
        if len(matches)>=2:return f"compare:{matches[0]}:{matches[1]}"
    for topic,phrases in TOPICS.items():
        if any(phrase in text for phrase in phrases): return topic
    for phrase,column in FULL_FEATURES.items():
        if phrase in text:return column
    if "distribution" in text:return "risk_distribution"
    return "overview" if "dataset" in text else None
