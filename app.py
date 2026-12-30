from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = Flask(__name__)

BASE = os.path.dirname(os.path.abspath(__file__))
students = pd.read_csv(os.path.join(BASE, "data", "students.csv"))
daily = pd.read_csv(os.path.join(BASE, "data", "daily_attendance.csv"))

FEATURES = ["Year", "CGPA", "Distance_KM", "Hostel",
            "Part_Time_Job", "Extracurricular"]

encoders = {}
for col in ["Hostel", "Part_Time_Job", "Extracurricular"]:
    encoders[col] = LabelEncoder()
    students[col] = encoders[col].fit_transform(students[col])

X = students[FEATURES]
y = students["At_Risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=150, random_state=42, class_weight="balanced"
)
model.fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test))

def make_charts():
    os.makedirs(os.path.join(BASE, "static"), exist_ok=True)

    # Attendance distribution
    plt.figure(figsize=(8, 4))
    plt.hist(students["Attendance_Percentage"], bins=15, color="#7048e8")
    plt.axvline(75, color="red", linestyle="--", label="75% threshold")
    plt.title("Student Attendance Distribution")
    plt.xlabel("Attendance Percentage")
    plt.ylabel("Number of Students")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "static", "distribution.png"))
    plt.close()

    # Daily attendance trend
    daily["Date"] = pd.to_datetime(daily["Date"])
    trend = daily.groupby("Date")["Present"].mean() * 100
    plt.figure(figsize=(8, 4))
    trend.plot(color="#7048e8")
    plt.title("Daily Attendance Trend")
    plt.xlabel("Date")
    plt.ylabel("Attendance (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "static", "daily_trend.png"))
    plt.close()

    # Monthly trend
    daily["Month"] = daily["Date"].dt.to_period("M").astype(str)
    monthly = daily.groupby("Month")["Present"].mean() * 100
    plt.figure(figsize=(8, 4))
    monthly.plot(kind="bar", color="#7048e8")
    plt.title("Monthly Attendance Trend")
    plt.ylabel("Attendance (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "static", "monthly_trend.png"))
    plt.close()

make_charts()

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    recommendation = None
    risk_probability = None

    if request.method == "POST":
        try:
            year = int(request.form["year"])
            cgpa = float(request.form["cgpa"])
            distance = float(request.form["distance"])
            hostel = request.form["hostel"]
            job = request.form["job"]
            activities = request.form["activities"]
            attendance = float(request.form["attendance"])

            if not (1 <= year <= 4 and 0 <= cgpa <= 10 and
                    0 <= distance <= 100 and 0 <= attendance <= 100):
                raise ValueError("Values are outside the valid range.")

            encoded = [
                year, cgpa, distance,
                encoders["Hostel"].transform([hostel])[0],
                encoders["Part_Time_Job"].transform([job])[0],
                encoders["Extracurricular"].transform([activities])[0]
            ]

            prob = model.predict_proba([encoded])[0][1]
            risk_probability = round(prob * 100, 2)
            prediction = "At Risk" if prob >= 0.5 or attendance < 75 else "Low Risk"

            if attendance < 75:
                recommendation = "Improve attendance immediately and meet the faculty advisor."
            elif prob >= 0.5:
                recommendation = "Monitor attendance weekly and create a personalized support plan."
            else:
                recommendation = "Maintain the current attendance and academic routine."

        except Exception as e:
            prediction = "Invalid Input"
            recommendation = str(e)

    at_risk = students[students["Attendance_Percentage"] < 75]
    avg = round(students["Attendance_Percentage"].mean(), 2)

    return render_template(
        "index.html",
        total=len(students),
        average=avg,
        risk_count=len(at_risk),
        accuracy=round(accuracy * 100, 2),
        prediction=prediction,
        recommendation=recommendation,
        risk_probability=risk_probability
    )

@app.route("/students")
def student_list():
    result = students.copy()
    result["Attendance_Percentage"] = result["Attendance_Percentage"].round(2)
    return render_template("students.html", students=result.to_dict("records"))

@app.route("/report")
def report():
    return render_template(
        "report.html",
        accuracy=round(accuracy * 100, 2),
        importance=dict(zip(FEATURES, model.feature_importances_))
    )

if __name__ == "__main__":
    app.run(debug=True)
