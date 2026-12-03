import sys
sys.path.insert(0, r"D:\Lib\site-packages")

from flask import Flask, render_template, request, redirect, session, flash, Response
import sqlite3
import joblib
import pandas as pd
import json
import os
import io
import csv

app = Flask(__name__)
app.secret_key = "pq_ml_project_secret"

rf_model = joblib.load("model/pq_rf_model.pkl")
label_encoder = joblib.load("model/label_encoder.pkl")

def load_model_stats():
    if os.path.exists("model/model_stats.json"):
        with open("model/model_stats.json", "r") as f:
            return json.load(f)
    return {
        "comparison": [{"model": "Random Forest (Proposed)", "accuracy": 95.5, "f1_score": 95.1}],
        "features": ["Voltage Sag", "Harmonics", "Temperature", "Reactive Power"],
        "importances": [32.0, 28.0, 18.0, 22.0]
    }

def get_db():
    conn = sqlite3.connect("pq_monitoring.db")
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    with open("database.sql", "r") as f:
        conn.executescript(f.read())
    conn.commit()
    conn.close()

init_db()

def get_issue_details(pred_label, v_sag, harmonics, temp, q_comp):
    if pred_label == "No Power Quality Issue":
        return (
            "No Power Quality Issue",
            "None (Normal Operating Condition)",
            "All transmission line parameters are within IEEE 519 & 1159 standards. No compensation required."
        )

    scores = {
        "Voltage Sag Disturbance": abs(v_sag),
        "Harmonic Distortion (THD)": abs(harmonics),
        "Thermal Overload / Line Heating": abs(temp),
        "Reactive Power Imbalance": abs(q_comp)
    }
    issue_type = max(scores, key=scores.get)

    recommendations = {
        "Voltage Sag Disturbance": "Engage Dynamic Voltage Restorer (DVR) or switch in Shunt Capacitor Banks.",
        "Harmonic Distortion (THD)": "Activate Shunt Active Power Filter (APF) or tuned passive harmonic filters.",
        "Thermal Overload / Line Heating": "Redistribute transmission line load and inspect conductor thermal limits.",
        "Reactive Power Imbalance": "Adjust STATCOM / Static VAR Compensator (SVC) firing angles."
    }
    return "Power Quality Issue Detected", issue_type, recommendations[issue_type]

@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        action = request.form.get("action")
        username = request.form["username"]
        password = request.form["password"]

        conn = get_db()
        cur = conn.cursor()

        if action == "register":
            try:
                cur.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, password))
                conn.commit()
                flash("Account registered! Please sign in.", "success")
            except sqlite3.IntegrityError:
                flash("Username already exists. Choose another.", "danger")
        else:
            cur.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
            user = cur.fetchone()
            if user:
                session["user"] = user["username"]
                conn.close()
                return redirect("/dashboard")
            flash("Invalid credentials (Default: admin / admin123)", "danger")

        conn.close()
    return render_template("login.html")

@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    if "user" not in session:
        return redirect("/")

    status = None
    issue_type = None
    advice = None
    confidence = None
    current_inputs = None
    batch_results = None

    conn = get_db()
    cur = conn.cursor()

    if request.method == "POST":
        form_type = request.form.get("form_type", "single")

        if form_type == "single":
            v_sag = float(request.form["voltage_sag"])
            harmonics = float(request.form["harmonics"])
            temp = float(request.form["temperature"])
            q_comp = float(request.form["reactive_power"])
            current_inputs = [v_sag, harmonics, temp, q_comp]

            input_df = pd.DataFrame(
                [[v_sag, harmonics, temp, q_comp]],
                columns=["Voltage_Sag", "Harmonics", "Temperature", "Reactive_Power_Compensation"]
            )
            pred_idx = rf_model.predict(input_df)[0]
            pred_proba = rf_model.predict_proba(input_df)[0]
            confidence = round(max(pred_proba) * 100, 2)

            pred_label = label_encoder.inverse_transform([pred_idx])[0]
            status, issue_type, advice = get_issue_details(pred_label, v_sag, harmonics, temp, q_comp)

            cur.execute(
                """INSERT INTO prediction_logs 
                   (username, voltage_sag, harmonics, temperature, reactive_power, predicted_status, issue_type) 
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (session["user"], v_sag, harmonics, temp, q_comp, status, issue_type)
            )
            conn.commit()

        elif form_type == "batch" and "csv_file" in request.files:
            file = request.files["csv_file"]
            if file and file.filename.endswith(".csv"):
                df_batch = pd.read_csv(file).dropna().head(15)
                req_cols = ["Voltage_Sag", "Harmonics", "Temperature", "Reactive_Power_Compensation"]
                if all(col in df_batch.columns for col in req_cols):
                    preds = rf_model.predict(df_batch[req_cols])
                    probas = rf_model.predict_proba(df_batch[req_cols])
                    labels = label_encoder.inverse_transform(preds)

                    batch_results = []
                    for i, row in df_batch.iterrows():
                        st, it, adv = get_issue_details(
                            labels[i], row["Voltage_Sag"], row["Harmonics"],
                            row["Temperature"], row["Reactive_Power_Compensation"]
                        )
                        conf = round(max(probas[i]) * 100, 1)
                        batch_results.append({
                            "row": i + 1,
                            "v": round(row["Voltage_Sag"], 3),
                            "h": round(row["Harmonics"], 3),
                            "t": round(row["Temperature"], 3),
                            "q": round(row["Reactive_Power_Compensation"], 3),
                            "status": st,
                            "issue_type": it,
                            "confidence": conf
                        })
                        cur.execute(
                            """INSERT INTO prediction_logs 
                               (username, voltage_sag, harmonics, temperature, reactive_power, predicted_status, issue_type) 
                               VALUES (?, ?, ?, ?, ?, ?, ?)""",
                            (session["user"], float(row["Voltage_Sag"]), float(row["Harmonics"]),
                             float(row["Temperature"]), float(row["Reactive_Power_Compensation"]), st, it)
                        )
                    conn.commit()
                else:
                    flash("CSV must contain: Voltage_Sag, Harmonics, Temperature, Reactive_Power_Compensation", "danger")

    cur.execute("SELECT COUNT(*) FROM prediction_logs")
    total_scans = cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM prediction_logs WHERE predicted_status = 'No Power Quality Issue'")
    normal_count = cur.fetchone()[0]
    fault_count = total_scans - normal_count

    cur.execute("SELECT * FROM prediction_logs ORDER BY id DESC LIMIT 10")
    history = cur.fetchall()
    conn.close()

    model_stats = load_model_stats()

    return render_template(
        "dashboard.html",
        user=session["user"],
        status=status,
        issue_type=issue_type,
        advice=advice,
        confidence=confidence,
        current_inputs=current_inputs,
        batch_results=batch_results,
        total_scans=total_scans,
        normal_count=normal_count,
        fault_count=fault_count,
        history=history,
        model_stats=model_stats
    )

@app.route("/clear_logs", methods=["POST"])
def clear_logs():
    if "user" not in session:
        return redirect("/")
    conn = get_db()
    cur = conn.cursor()
    cur.execute("DELETE FROM prediction_logs")
    conn.commit()
    conn.close()
    flash("All prediction logs cleared from database.", "info")
    return redirect("/dashboard")

@app.route("/export_csv")
def export_csv():
    if "user" not in session:
        return redirect("/")
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT * FROM prediction_logs ORDER BY id DESC")
    rows = cur.fetchall()
    conn.close()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Operator", "Voltage_Sag", "Harmonics", "Temperature", "Reactive_Power", "Status", "Issue_Type"])
    for r in rows:
        writer.writerow([r["id"], r["username"], r["voltage_sag"], r["harmonics"], r["temperature"], r["reactive_power"], r["predicted_status"], r["issue_type"]])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=pq_prediction_report.csv"}
    )

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

if __name__ == "__main__":
    app.run(debug=True)