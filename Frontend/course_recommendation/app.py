from flask import Flask, render_template, request, redirect, url_for, session
import os
import json
import torch
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../Backend')))
from book_to_course_recommender import ImprovedCrossDomainRecommender

app = Flask(__name__)
app.secret_key = "secret123"

USERS_FILE = "users.json"
if not os.path.exists(USERS_FILE):
    with open(USERS_FILE, "w") as f:
        json.dump({}, f)

def load_users():
    with open(USERS_FILE, "r") as f:
        return json.load(f)

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f)

recommender = ImprovedCrossDomainRecommender()
initialized = False

@app.route("/")
def home():
    return render_template("login.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        users = load_users()
        if username in users:
            return render_template("register.html", error="Username already exists!")
        users[username] = password
        save_users(users)
        return redirect(url_for("home"))
    return render_template("register.html")

@app.route("/login", methods=["POST"])
def login():
    username = request.form.get("username")
    password = request.form.get("password")
    users = load_users()
    if username in users and users[username] == password:
        session["user"] = username
        return redirect(url_for("review"))
    else:
        return render_template("login.html", error="Invalid credentials, try again!")

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("home"))

@app.route("/review", methods=["GET", "POST"])
def review():
    global initialized
    if "user" not in session:
        return redirect(url_for("home"))

    if not initialized:
        recommender.load_process(
            books_path=os.path.abspath(os.path.join(os.path.dirname(__file__), '../../Backend/books.csv')),
            courses_path=os.path.abspath(os.path.join(os.path.dirname(__file__), '../../Backend/coursea_data.csv')),
        )
        recommender.simulate_user_interactions()
        recommender.build_hetero_graph()
        recommender.train()
        initialized = True

    if request.method == "POST":
        query_text = request.form.get("review", "").strip()
        if not query_text:
            return render_template("review.html", error="Please enter a query.")
        recs = recommender.recommend(query_text, top_k=5)
        if not recs:
            return render_template("review.html", error="No matching book or course found.")
        return render_template("result.html", recs=recs, review=query_text)

    return render_template("review.html")

if __name__ == "__main__":
    app.run(debug=True)
