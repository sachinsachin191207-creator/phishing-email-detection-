"""Flask web interface for phishing email detection."""
from flask import Flask, render_template, request
from classifier import predict_email

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    email_text = ""
    error = None
    if request.method == "POST":
        email_text = request.form.get("email_text", "")
        try:
            result = predict_email(email_text)
        except (ValueError, FileNotFoundError) as exc:
            error = str(exc)
    return render_template("index.html", result=result, email_text=email_text, error=error)

if __name__ == "__main__":
    app.run(debug=True)
