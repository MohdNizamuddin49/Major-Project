import os
import io
import math
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, r2_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC
from xgboost import XGBClassifier

app = Flask(__name__, static_folder="static")
CORS(app)

# Global model variables
best_model = None
best_model_name = None
best_mode = None
scaler = None
reg = None
freq_maps = {}
low_card = []
high_r = []
low_r = []
X_cols = []
Xr_cols = []
score_cols = ["ssc_p", "hsc_p", "degree_p", "etest_p", "mba_p"]

# Model initialization flag
models_loaded = False

def train_models():
    global best_model, best_model_name, best_mode, scaler, reg, freq_maps, low_card, high_r, low_r, X_cols, Xr_cols, models_loaded, score_cols
    
    path = ".\\"
    csv_file = "Placement_Data.csv"
    
    # Try multiple paths for the CSV
    csv_path = os.path.join(os.path.dirname(__file__), csv_file)
    if not os.path.exists(csv_path):
        # maybe it's one directory up
        csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), csv_file)
        
    if not os.path.exists(csv_path):
        print(f"ERROR: Dataset '{csv_file}' not found. Please place it in the application folder.")
        # Create a dummy model or return
        return False
        
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    
    df["salary"] = pd.to_numeric(df["salary"], errors="coerce")
    
    for c in score_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        
    df["avg_score"] = df[score_cols].mean(axis=1)
    df["placed"] = df["status"].map({"Placed": 1, "Not Placed": 0}).astype(int)
    
    for col in df.columns:
        if col == "salary": 
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna("Unknown")
            
    placed_df = df[df["placed"] == 1].copy()
    
    drop_cols = ["sl_no", "status", "salary"] 
    drop_cols = [c for c in drop_cols if c in df.columns]
    
    X_raw = df.drop(columns=drop_cols + ["placed"], errors="ignore")
    y = df["placed"].astype(int)
    
    cat_cols = X_raw.select_dtypes(include=["object"]).columns.tolist()
    
    low_card.clear()
    high_card = []
    for c in cat_cols:
        nuniq = X_raw[c].nunique(dropna=True)
        if nuniq <= 10:
            low_card.append(c)
        else:
            high_card.append(c)
            
    freq_maps.clear()
    for c in high_card:
        freq = X_raw[c].value_counts(normalize=True)
        freq_maps[c] = freq
        X_raw[c] = X_raw[c].map(freq).fillna(0)
        
    X = pd.get_dummies(X_raw, columns=low_card, drop_first=True)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    X_cols = X.columns.tolist()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        "Random Forest": ("raw", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, class_weight="balanced")),
        "Logistic Regression": ("scaled", LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Support Vector Machine": ("scaled", SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, class_weight="balanced")),
        "XGBoost": ("raw", XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.06, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, random_state=42, eval_metric="logloss"))
    }
    
    results = []
    
    for name, (mode, model) in models.items():
        if mode == "scaled":
            model.fit(X_train_scaled, y_train)
            prob = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            prob = model.predict_proba(X_test)[:, 1]
            
        auc = roc_auc_score(y_test, prob)
        results.append((name, auc))
        
    results.sort(key=lambda x: x[1], reverse=True)
    best_model_name = results[0][0]
    best_mode, best_model = models[best_model_name]
    
    print(f"Best Placement Model Selected: {best_model_name}")
    
    # Train Salary Regressor
    placed_reg = df[(df["placed"] == 1) & (df["salary"].notna())].copy()
    Xr_raw = placed_reg.drop(columns=["salary", "status", "placed", "sl_no"], errors="ignore")
    
    cat_r = Xr_raw.select_dtypes(include=["object"]).columns.tolist()
    low_r.clear()
    high_r.clear()
    low_r = [c for c in cat_r if Xr_raw[c].nunique() <= 10]
    high_r = [c for c in cat_r if Xr_raw[c].nunique() > 10]
    
    for c in high_r:
        freq = Xr_raw[c].value_counts(normalize=True)
        Xr_raw[c] = Xr_raw[c].map(freq).fillna(0)
        
    Xr = pd.get_dummies(Xr_raw, columns=low_r, drop_first=True)
    Xr = Xr.replace([np.inf, -np.inf], np.nan).fillna(0)
    Xr_cols = Xr.columns.tolist()
    
    yr = placed_reg["salary"].values
    
    reg = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1)
    reg.fit(Xr, yr)
    
    print("Models successfully trained and loaded!")
    models_loaded = True
    return True

def predict_one_candidate(candidate_dict):
    one = pd.DataFrame([candidate_dict]).copy()
    
    for c in score_cols:
        if c in one.columns:
            one[c] = pd.to_numeric(one[c], errors="coerce")
            
    existing = [c for c in score_cols if c in one.columns]
    if len(existing) > 0:
        one["avg_score"] = one[existing].mean(axis=1)
        
    for c in one.columns:
        if pd.api.types.is_numeric_dtype(one[c]):
            one[c] = one[c].fillna(0)
        else:
            one[c] = one[c].fillna("Unknown")
            
    for c in ["sl_no", "status", "salary", "placed"]:
        if c in one.columns:
            one = one.drop(columns=[c])
            
    for c, freq in freq_maps.items():
        if c in one.columns:
            one[c] = one[c].map(freq).fillna(0)
            
    one_enc = pd.get_dummies(one, columns=[c for c in low_card if c in one.columns], drop_first=True)
    
    for col in X_cols:
        if col not in one_enc.columns:
            one_enc[col] = 0
    one_enc = one_enc[X_cols]
    
    if best_mode == "scaled":
        one_scaled = scaler.transform(one_enc)
        prob = float(best_model.predict_proba(one_scaled)[:, 1])
    else:
        prob = float(best_model.predict_proba(one_enc)[:, 1])
        
    # Use Probability threshold for classification (e.g., >= 0.50 is Placed)
    # This fixes issues where standard predict() might be too harsh
    pred = 1 if prob >= 0.50 else 0
        
    salary_pred = None
    if pred == 1:
        one_r = pd.DataFrame([candidate_dict]).copy()
        for c in score_cols:
            if c in one_r.columns:
                one_r[c] = pd.to_numeric(one_r[c], errors="coerce")
        existing2 = [c for c in score_cols if c in one_r.columns]
        if len(existing2) > 0:
            one_r["avg_score"] = one_r[existing2].mean(axis=1)
            
        for c in ["salary", "status", "placed", "sl_no"]:
            if c in one_r.columns:
                one_r = one_r.drop(columns=[c])
                
        for c in one_r.columns:
            if pd.api.types.is_numeric_dtype(one_r[c]):
                one_r[c] = one_r[c].fillna(0)
            else:
                one_r[c] = one_r[c].fillna("Unknown")
                
        for c in high_r:
            one_r[c] = 0
            
        one_r = pd.get_dummies(one_r, columns=[c for c in low_r if c in one_r.columns], drop_first=True)
        
        for col in Xr_cols:
            if col not in one_r.columns:
                one_r[col] = 0
        one_r = one_r[Xr_cols]
        
        salary_pred = float(reg.predict(one_r))
        
    return pred, prob, salary_pred

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/<path:filename>")
def static_files(filename):
    return send_from_directory("static", filename)

@app.route("/predict", methods=["POST"])
def predict():
    if not models_loaded:
        # Fallback if csv not present
        return jsonify({
            "error": "Model uninitialized because dataset (Placement_Data.csv) is missing. Place it in the app directory."
        }), 500
        
    try:
        data = request.json
        pred, prob, sal = predict_one_candidate(data)
        
        # Override logic explicitly requested by user based on percentage/CGPA ranges
        try:
            ssc_p = float(data.get('ssc_p', 0))
            hsc_p = float(data.get('hsc_p', 0))
            deg_p = float(data.get('degree_p', 0))
            
            # Treat values <= 10 as CGPA and convert them to Percentage
            if ssc_p <= 10.0 and ssc_p > 0: ssc_p *= 10
            if hsc_p <= 10.0 and hsc_p > 0: hsc_p *= 10
            if deg_p <= 10.0 and deg_p > 0: deg_p *= 10
            
            avg_score = (ssc_p + hsc_p + deg_p) / 3.0
            
            if avg_score < 50:
                pred = 0
                prob = min(prob, 0.45)
                status_text = "Not Placed"
                suggestions = "Suggestions to Improve: Your academic scores are quite low. Focus heavily on upskilling, doing technical certifications (AWS, Azure), building practical projects, and enhancing your coding skills on LeetCode/HackerRank."
                sal = None
            elif avg_score <= 80:
                pred = 1
                prob = max(prob, 0.65)
                status_text = "Placed (Average)"
                suggestions = "Apply to Top Service MNCs: TCS, Infosys, Wipro, Cognizant, Tech Mahindra. You have a decent average! Focus on company-specific aptitude and interview prep."
                if not sal: sal = 300000 + (avg_score * 1000)
            else:
                pred = 1
                prob = max(prob, 0.90)
                status_text = "Placed"
                suggestions = "Apply to Top Product MNCs: Microsoft, Amazon, Google, IBM, Capgemini, Accenture. Your excellent academic record makes you highly competitive! Keep preparing for advanced technical interviews."
                if not sal: sal = 500000 + (avg_score * 2000)
                
        except Exception:
            # Fallback if parsing fails
            status_text = "Placed" if pred == 1 else "Not Placed"
            suggestions = "Apply to Top MNCs!" if pred == 1 else "Focus on certifications and projects!"
            
        return jsonify({
            "placed": int(pred),
            "probability": round(float(prob), 4),
            "salary": round(float(sal), 2) if sal else None,
            "suggestions": suggestions,
            "status_text": status_text
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    train_models()
    # To run on different port or host, specify them inside app.run!
    app.run(debug=True, use_reloader=False, port=5001)
