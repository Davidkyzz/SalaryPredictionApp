# ==========================
# IMPORT LIBRARIES
# ==========================

from flask import Flask, render_template, request
import pandas as pd
import joblib


# CREATE FLASK APPLICATION


app = Flask(__name__)


# LOAD TRAINED MODEL


model = joblib.load("salary_model.pkl")

# Load the feature names used during training
columns = joblib.load("columns.pkl")

# HOME PAGE

@app.route("/")
def home():
    return render_template("index.html")

# PREDICTION PAGE


@app.route("/predict", methods=["POST"])
def predict():

    # Get values from the form
    

    years_experience = float(request.form["years_experience"])

    education_level = request.form["education_level"]

    department = request.form["department"]

    location = request.form["location"]

    employment_type = request.form["employment_type"]

    job_level = request.form["job_level"]

    certifications_count = int(request.form["certifications_count"])

    performance_score = float(request.form["performance_score"])

    remote_work_ratio_pct = float(request.form["remote_work_ratio_pct"])

    # Create empty dictionary
    
    input_data = {}

    for col in columns:
        input_data[col] = 0

    # Numerical values


    input_data["years_experience"] = years_experience

    input_data["certifications_count"] = certifications_count

    input_data["performance_score"] = performance_score

    input_data["remote_work_ratio_pct"] = remote_work_ratio_pct


    # Categorical values

    education_col = f"education_level_{education_level}"

    department_col = f"department_{department}"

    location_col = f"location_{location}"

    employment_col = f"employment_type_{employment_type}"

    job_col = f"job_level_{job_level}"

    if education_col in input_data:
        input_data[education_col] = 1

    if department_col in input_data:
        input_data[department_col] = 1

    if location_col in input_data:
        input_data[location_col] = 1

    if employment_col in input_data:
        input_data[employment_col] = 1

    if job_col in input_data:
        input_data[job_col] = 1

    # Convert dictionary to DataFrame

    input_df = pd.DataFrame([input_data])

    # Predict salary
    

    prediction = model.predict(input_df)[0]

    prediction = round(prediction, 2)

    return render_template(
        "result.html",
        prediction=prediction
    )


# RUN APPLICATION

if __name__ == "__main__":
    app.run(debug=True)