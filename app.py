from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    category = None

    if request.method == "POST":
        text = request.form["text"]

        vector = vectorizer.transform([text])
        proba = model.predict_proba(vector)[0]

        good_score = proba[0]
        toxic_score = proba[1]

        if toxic_score > good_score:
            result = "Toxic Text ❌"
            confidence = round(toxic_score * 100, 2)
            category = "TOXIC"
        else:
            result = "Good Text ✅"
            confidence = round(good_score * 100, 2)
            category = "GOOD"

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        category=category
    )

if __name__ == "__main__":
    app.run(debug=True)