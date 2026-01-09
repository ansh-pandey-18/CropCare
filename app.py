from flask import Flask, render_template, request, redirect, session, send_file
import os
import math
import cv2
import numpy as np
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader

from predict import DiseasePredictor, parse_class_name
from disease_solutions import DiseaseSolutionProvider


# ---------------------- Helper Functions ----------------------

def calculate_severity(image_path):
    try:
        img = cv2.imread(image_path)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        lower = np.array([10, 50, 50])
        upper = np.array([30, 255, 255])

        mask = cv2.inRange(hsv, lower, upper)

        infected_pixels = np.sum(mask > 0)
        total_pixels = mask.shape[0] * mask.shape[1]

        severity = (infected_pixels / total_pixels) * 100
        return round(severity, 2)
    except:
        return 0


def calculate_mortality(severity):
    spread_rate = 0.08  
    days = 5
    mortality = severity * math.exp(spread_rate * days)
    return min(100, round(mortality))


def get_seasonal_risk(region, crop):
    month = datetime.now().month

    conn = sqlite3.connect("cropcare.db")
    cur = conn.cursor()

    cur.execute("""
        SELECT risk_score, risk_level, disease
        FROM seasonal_risk
        WHERE region=? AND crop=?
        AND (
            (start_month <= end_month AND ? BETWEEN start_month AND end_month)
            OR
            (start_month > end_month AND (? >= start_month OR ? <= end_month))
        )
    """, (region, crop, month, month, month))

    row = cur.fetchone()
    conn.close()

    if row:
        return row[0], row[1], row[2]

    return 0, "Low", "None"


def save_prediction(user_id, img_path, disease, conf, severity, mortality, region, risk_score):
    conn = sqlite3.connect("cropcare.db")
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO predictions (user_id, image_path, disease, confidence, severity, mortality, region, risk_score)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (user_id, img_path, disease, conf, severity, mortality, region, risk_score))

    conn.commit()
    conn.close()


# ---------------------- Flask App Setup ----------------------

app = Flask(__name__)
app.secret_key = "supersecret123"

app.config["UPLOAD_FOLDER"] = "static/uploads"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

MODEL_PATH = 'models/best_model.pth'
MAPPING_PATH = 'checkpoints/class_mappings.json'
SOLUTIONS_PATH = 'disease_solutions.json'

predictor = DiseasePredictor(MODEL_PATH, MAPPING_PATH)
solution_provider = DiseaseSolutionProvider(SOLUTIONS_PATH)


# ---------------------- AUTH ROUTES ----------------------

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"]
        email = request.form["email"]
        password = generate_password_hash(request.form["password"])
        region = request.form["region"]

        conn = sqlite3.connect("cropcare.db")
        cur = conn.cursor()

        try:
            cur.execute("""
                INSERT INTO users (name, email, password, region)
                VALUES (?, ?, ?, ?)
            """, (name, email, password, region))
            conn.commit()
        except:
            return render_template("register.html", message="Email already exists!")

        conn.close()
        return redirect("/login")

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        conn = sqlite3.connect("cropcare.db")
        cur = conn.cursor()

        cur.execute("SELECT * FROM users WHERE email=?", (email,))
        user = cur.fetchone()
        conn.close()

        if user and check_password_hash(user[3], password):
            session["user_id"] = user[0]
            session["name"] = user[1]
            session["email"] = user[2]
            session["region"] = user[6]
            return redirect("/")
        else:
            return render_template("login.html", message="Invalid email or password!")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


# ---------------------- PROFILE ROUTE ----------------------

@app.route("/profile", methods=["GET", "POST"])
def profile():
    if "user_id" not in session:
        return redirect("/login")

    conn = sqlite3.connect("cropcare.db")
    cur = conn.cursor()

    cur.execute("SELECT * FROM users WHERE id=?", (session["user_id"],))
    u = cur.fetchone()

    user = {
        "id": u[0],
        "name": u[1],
        "email": u[2],
        "phone": u[4],
        "age": u[5],
        "region": u[6],
        "farm_area": u[7],
    }

    if request.method == "POST":
        name = request.form["name"]
        region = request.form["region"]
        phone = request.form["phone"]
        age = request.form["age"]
        farm_area = request.form["farm_area"]

        cur.execute("""
            UPDATE users
            SET name=?, region=?, phone=?, age=?, farm_area=?
            WHERE id=?
        """, (name, region, phone, age, farm_area, session["user_id"]))

        conn.commit()
        conn.close()

        session["region"] = region

        return render_template("profile.html", user=user, message="Profile updated successfully!")

    conn.close()
    return render_template("profile.html", user=user)


# ---------------------- HOME PAGE ----------------------

@app.route("/")
def home():
    if "user_id" not in session:
        return redirect("/login")
    return render_template("index.html")


# ---------------------- PREDICT ROUTE ----------------------

@app.route("/predict", methods=["POST"])
def predict():
    if "user_id" not in session:
        return redirect("/login")

    if 'file' not in request.files:
        return redirect("/")

    file = request.files['file']
    if file.filename == "":
        return redirect("/")

    save_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(save_path)

    preds = predictor.predict(save_path, top_k=3)
    top_class, top_conf = preds[0]

    crop, disease = parse_class_name(top_class)
    solution = solution_provider.get_solution(top_class)

    severity = calculate_severity(save_path)
    mortality = calculate_mortality(severity)

    seasonal_score, seasonal_level, seasonal_disease = get_seasonal_risk(session["region"], crop)

    risk_score = round((seasonal_score + severity + mortality) / 3)

    save_prediction(session["user_id"], save_path, disease, top_conf,
                    severity, mortality, session["region"], risk_score)

    return render_template("index.html",
                           uploaded_image=save_path,
                           predictions=preds,
                           crop=crop,
                           disease=disease,
                           confidence=round(top_conf, 2),
                           solution=solution,
                           severity=severity,
                           mortality=mortality,
                           seasonal_level=seasonal_level,
                           seasonal_disease=seasonal_disease,
                           risk_score=risk_score)


# ---------------------- HISTORY PAGE ----------------------

@app.route("/history")
def history():
    if "user_id" not in session:
        return redirect("/login")

    conn = sqlite3.connect("cropcare.db")
    cur = conn.cursor()

    cur.execute("""
        SELECT image_path, disease, confidence, severity, mortality, region, risk_score, timestamp
        FROM predictions
        WHERE user_id=?
        ORDER BY timestamp DESC
    """, (session["user_id"],))

    records = cur.fetchall()
    conn.close()

    return render_template("history.html", records=records)


# ---------------------- DASHBOARD ROUTE ----------------------

@app.route("/dashboard")
def dashboard():
    if "user_id" not in session:
        return redirect("/login")

    conn = sqlite3.connect("cropcare.db")
    cur = conn.cursor()

    cur.execute("""
        SELECT image_path, disease, confidence, severity, mortality, region, risk_score, timestamp
        FROM predictions
        WHERE user_id=?
        ORDER BY timestamp DESC
        LIMIT 20
    """, (session["user_id"],))

    rows = cur.fetchall()
    conn.close()

    if not rows:
        return render_template("dashboard.html",
                               labels=[], severities=[], mortalities=[], risks=[],
                               disease_pairs=[], stats={
                                   "user_name": session["name"],
                                   "region": session["region"],
                                   "total_predictions": 0,
                                   "avg_severity": 0,
                                   "avg_mortality": 0,
                                   "avg_risk": 0,
                                   "max_severity": 0,
                                   "max_sev_time": ""
                               })

    rows = rows[::-1]

    labels = [r[7] for r in rows]
    severities = [float(r[3]) for r in rows]
    mortalities = [float(r[4]) for r in rows]
    risks = [float(r[6]) for r in rows]

    disease_count = {}
    for r in rows:
        disease_count[r[1]] = disease_count.get(r[1], 0) + 1

    disease_pairs = sorted(disease_count.items(), key=lambda x: x[1], reverse=True)

    total = len(rows)
    avg_sev = round(sum(severities)/total, 1)
    avg_mort = round(sum(mortalities)/total, 1)
    avg_risk = round(sum(risks)/total, 1)

    max_sev = max(severities)
    max_idx = severities.index(max_sev)
    max_time = labels[max_idx]

    stats = {
        "user_name": session["name"],
        "region": session["region"],
        "total_predictions": total,
        "avg_severity": avg_sev,
        "avg_mortality": avg_mort,
        "avg_risk": avg_risk,
        "max_severity": max_sev,
        "max_sev_time": max_time
    }

    return render_template("dashboard.html",
                       labels=labels,
                       severities=severities,
                       mortalities=mortalities,
                       risks=risks,
                       disease_pairs=disease_pairs,
                       disease_labels=[d[0] for d in disease_pairs],
                       stats=stats)



# ---------------------- PDF DOWNLOAD ROUTE ----------------------

@app.route("/download_report")
def download_report():
    if "user_id" not in session:
        return redirect("/login")

    # query parameters
    img = request.args.get("img")
    disease = request.args.get("disease")
    crop = request.args.get("crop")
    conf = request.args.get("conf")
    sev = request.args.get("sev")
    mort = request.args.get("mort")
    risk = request.args.get("risk")

    # save path
    pdf_path = "static/report.pdf"

    # generate PDF
    c = canvas.Canvas(pdf_path, pagesize=A4)
    width, height = A4

    c.setFont("Helvetica-Bold", 22)
    c.drawString(50, height - 60, "CropCare AI — Disease Report")

    c.setFont("Helvetica", 14)
    c.drawString(50, height - 110, f"Farmer: {session['name']}")
    c.drawString(50, height - 135, f"Region: {session['region']}")
    c.drawString(50, height - 160, f"Detected Crop: {crop}")
    c.drawString(50, height - 185, f"Disease: {disease}")
    c.drawString(50, height - 210, f"Confidence: {conf}%")
    c.drawString(50, height - 235, f"Severity: {sev}%")
    c.drawString(50, height - 260, f"Mortality: {mort}%")
    c.drawString(50, height - 285, f"Risk Score: {risk}%")

    # insert image
    try:
        img_reader = ImageReader(img)
        c.drawImage(img_reader, 50, height - 550, width=250, height=250)
    except:
        pass

    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 580, "Recommendations:")

    y = height - 610
    slot = solution_provider.get_solution(f"{crop}___{disease}")

    # ---------- FIXED INDENTATION BELOW ----------
    if isinstance(slot, dict) and "treatment" in slot:
        for step in slot["treatment"]:
            c.setFont("Helvetica", 12)
            c.drawString(50, y, f"- {step}")
            y -= 20
    else:
        c.setFont("Helvetica", 12)
        c.drawString(50, y, "- No treatment data available.")

    c.save()
    return send_file(pdf_path, as_attachment=True)


# -----------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True)
