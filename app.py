from flask import Flask, request, jsonify
import joblib
import pandas as pd

# Create Flask Application
app = Flask(__name__)


model = joblib.load("model.pkl")

# Define the url of our homepage
@app.route("/")
def home():
    return "ML Prediction API is Running!"

# @app.route("/predict") create a prediction endpoint
# method = ["post"] means this route accept post request
@app.route("/predict",methods = ["POST"])
def predict():
    data = request.get_json()
    hours = data['hours']

    input_data = pd.DataFrame({
        "hours" : [hours]
    })

    prediction = model.predict(input_data)

    # jsonify is convert the result or the predicted marks in json format.
    return jsonify({
        "predicted_marks" : float(prediction[0])
    })

# Entry point 
if __name__  == "__main__":
    app.run(debug = True)