from flask import Flask, render_template, request, redirect, url_for, session, flash
import numpy as np
import cv2
from tensorflow.keras.models import load_model
import os
import re

# ===== NEW IMPORTS ADDED =====
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import json

app = Flask(__name__)
app.secret_key = "super_secret_key_123"

# ===== DATABASE CONFIG ADDED =====
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///traffic.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# =========================
# Safe model loading (UNCHANGED)
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = load_model(os.path.join(BASE_DIR, "model.h5"))

# =========================
# 43 Classes (UNCHANGED)
# =========================
classes = {
    0: 'Speed limit (20km/h)',
    1: 'Speed limit (30km/h)',
    2: 'Speed limit (50km/h)',
    3: 'Speed limit (60km/h)',
    4: 'Speed limit (70km/h)',
    5: 'Speed limit (80km/h)',
    6: 'End of speed limit (80km/h)',
    7: 'Speed limit (100km/h)',
    8: 'Speed limit (120km/h)',
    9: 'No passing',
    10: 'No passing for vehicles over 3.5 tons',
    11: 'Right-of-way at intersection',
    12: 'Priority road',
    13: 'Yield',
    14: 'Stop',
    15: 'No vehicles',
    16: 'Vehicles over 3.5 tons prohibited',
    17: 'No entry',
    18: 'General caution',
    19: 'Dangerous curve left',
    20: 'Dangerous curve right',
    21: 'Double curve',
    22: 'Bumpy road',
    23: 'Slippery road',
    24: 'Road narrows on the right',
    25: 'Road work',
    26: 'Traffic signals',
    27: 'Pedestrians',
    28: 'Children crossing',
    29: 'Bicycles crossing',
    30: 'Beware of ice/snow',
    31: 'Wild animals crossing',
    32: 'End of all speed and passing limits',
    33: 'Turn right ahead',
    34: 'Turn left ahead',
    35: 'Ahead only',
    36: 'Go straight or right',
    37: 'Go straight or left',
    38: 'Keep right',
    39: 'Keep left',
    40: 'Roundabout mandatory',
    41: 'End of no passing',
    42: 'End of no passing by vehicles over 3.5 tons'
}

# =========================
# DATABASE TABLES ADDED
# =========================
class UserDB(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100))
    vehicle_number = db.Column(db.String(20))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class PredictionDB(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100))
    vehicle_number = db.Column(db.String(20))
    image_path = db.Column(db.String(200))
    predicted_class = db.Column(db.String(200))
    confidence = db.Column(db.Float)
    top3 = db.Column(db.Text)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

# =========================
# Preprocess (UNCHANGED)
# =========================
def preprocess_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (32, 32))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img / 255.0
    img = img.reshape(1, 32, 32, 1)
    return img

# =========================
# SIMPLE USER STORAGE (UNCHANGED)
# =========================
users = {}
vehicle_regex = r'^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$'

# =========================
# HOME ROUTE (UNCHANGED)
# =========================
@app.route('/')
def home():
    if "user" not in session:
        return render_template("login.html")
    return render_template('index.html')

# =========================
# REGISTER (DB SAVE ADDED)
# =========================
@app.route('/register', methods=['GET', 'POST'])
def register():

    if request.method == 'POST':
        username = request.form.get("username")
        vehicle = request.form.get("vehicle").upper()

        if not re.match(vehicle_regex, vehicle):
            flash("Invalid Vehicle Number Format", "error")
            return redirect(url_for("register"))

        if username in users:
            flash("Username already exists", "error")
            return redirect(url_for("register"))

        users[username] = vehicle

        new_user = UserDB(username=username, vehicle_number=vehicle)
        db.session.add(new_user)
        db.session.commit()

        flash("Registration Successful! Please Login.", "success")
        return redirect(url_for("home"))

    return render_template("register.html")

# =========================
# LOGIN (UNCHANGED)
# =========================
@app.route('/login', methods=['POST'])
def login():
    username = request.form.get("username")
    vehicle = request.form.get("vehicle").upper()

    if username in users and users[username] == vehicle:
        session["user"] = username
        flash("Login Successful", "success")
        return redirect(url_for("home"))

    flash("Invalid Credentials", "error")
    return redirect(url_for("home"))

# =========================
# LOGOUT (UNCHANGED)
# =========================
@app.route('/logout')
def logout():
    session.pop("user", None)
    flash("Logged out successfully", "success")
    return redirect(url_for("home"))

# =========================
# PREDICT (HISTORY SAVE ADDED)
# =========================
@app.route('/predict', methods=['POST'])
def predict():

    if "user" not in session:
        return redirect(url_for("home"))

    if 'file' not in request.files:
        return "No file uploaded"

    file = request.files['file']

    if file.filename == '':
        return "No file selected"

    filepath = os.path.join("static", "temp.jpg")
    file.save(filepath)

    img = preprocess_image(filepath)
    prediction = model.predict(img)

    class_index = np.argmax(prediction)
    confidence = round(float(np.max(prediction)) * 100, 2)
    predicted_sign = classes[class_index]

    top3_indexes = prediction[0].argsort()[-3:][::-1]
    top3_list = []
    for i in top3_indexes:
        top3_list.append({
            "label": classes[i],
            "confidence": round(float(prediction[0][i]) * 100, 2)
        })

    new_record = PredictionDB(
        username=session["user"],
        vehicle_number=users[session["user"]],
        image_path=filepath,
        predicted_class=predicted_sign,
        confidence=confidence,
        top3=json.dumps(top3_list)
    )

    db.session.add(new_record)
    db.session.commit()

    return render_template(
        'result.html',
        prediction=predicted_sign,
        confidence=confidence,
        image_path=filepath,
        username=session["user"]
    )

# =========================
# HISTORY ROUTE
# =========================
@app.route('/history')
def history():

    if "user" not in session:
        return redirect(url_for("home"))

    records = PredictionDB.query.filter_by(
        username=session["user"]
    ).order_by(PredictionDB.timestamp.desc()).all()

    return render_template("history.html", records=records)

# =========================
# DELETE RECORD
# =========================
@app.route('/delete/<int:id>')
def delete_record(id):

    record = PredictionDB.query.get(id)
    if record:
        db.session.delete(record)
        db.session.commit()

    return redirect(url_for("history"))

# =========================
# CLEAR HISTORY
# =========================
@app.route('/clear_history')
def clear_history():

    if "user" in session:
        PredictionDB.query.filter_by(username=session["user"]).delete()
        db.session.commit()

    return redirect(url_for("history"))

# =========================
# FIXED APPLICATION CONTEXT
# =========================
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True, port=8000)