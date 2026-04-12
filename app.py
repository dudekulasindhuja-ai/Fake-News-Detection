import sqlite3
from flask import Flask, render_template, request, redirect, url_for, session
import pickle
from utils import clean_text
import os

app = Flask(__name__)
app.secret_key = "your_secret_key_here"

model = pickle.load(open("models/model.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

@app.route("/")
def home():
    return render_template("landing.html")

@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/features")
def features():
    return render_template("features.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = sqlite3.connect("database.db")
        c = conn.cursor()

        try:
            c.execute("INSERT INTO users (username, password) VALUES (?, ?)",
                      (username, password))
            conn.commit()
            conn.close()
            return redirect(url_for("login"))
        except:
            conn.close()
            return "Username already exists"

    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():

    error = None
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"].strip()

        print("Entered:", username, password)

        conn = sqlite3.connect("database.db")
        c = conn.cursor()

        c.execute("SELECT * FROM users WHERE username=? AND password=?",
                  (username, password))
        user = c.fetchone()

        print("Database Result:", user)

        conn.close()

        if user:
            session["user_id"] = user[0]
            return redirect(url_for("dashboard"))
        else:
            error = "Invalid username or password"

    return render_template("login.html",error=error)

@app.route("/predict", methods=["POST"])
def predict():

    if "user_id" not in session:
        return redirect(url_for("login"))
        
    text = request.form.get("news")

    if not text or text.strip() == "":
        return render_template("index.html", prediction="Please enter valid text.")

    try:
        cleaned = clean_text(text)
        vectorized = vectorizer.transform([cleaned])

        prediction = model.predict(vectorized)[0]
        probabilites = model.predict_proba(vectorized)[0]

        probability = probabilites[prediction]

        result = "Real News" if prediction == 1 else "Fake News"

        conn = sqlite3.connect("database.db")
        c = conn.cursor()

        c.execute("""
        INSERT INTO history (user_id, news_text, prediction, confidence)
        VALUES (?, ?, ?, ?)
        """, (session["user_id"], text, result, probability * 100))

        conn.commit()
        conn.close()

    except Exception as e:
        result = "Error during prediction"
        probability = None

    return render_template("index.html",
                           prediction=result,
                           confidence=round(probability * 100, 2) if probability is not None else None)
  

@app.route("/predict_page")
def predict_page():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("index.html")    

def init_db():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        password TEXT
    )
    """)

    c.execute("""
    CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        news_text TEXT,
        prediction TEXT,
        confidence REAL
    )
    """)

    conn.commit()
    conn.close()

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))    

@app.route("/dashboard")
def dashboard():
    if "user_id" not in session:    
        return redirect(url_for("login"))

    conn = sqlite3.connect("database.db")
    c = conn.cursor()

    c.execute(""" SELECT news_text, prediction, confidence 
              FROM history
              WHERE user_id = ?
              ORDER BY id DESC 
              """, (session["user_id"],))

    history = c.fetchall()
    conn.close()

    return render_template("dashboard.html", history=history)

if __name__ == "__main__":
    init_db()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000))) 
