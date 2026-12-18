import os
from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model and saved information
model = joblib.load("disease_model.pkl")
symptom_columns = joblib.load("symptom_columns.pkl")
accuracy = joblib.load("model_accuracy.pkl")
model_name = joblib.load("model_name.pkl")


# Disease descriptions
disease_descriptions = {
    "Fungal infection": "An infection caused by fungi.",
    "Allergy": "An immune system reaction to a substance such as dust, pollen or certain foods.",
    "GERD": "A condition in which stomach contents repeatedly flow back into the food pipe.",
    "Chronic cholestasis": "A condition involving reduced or blocked bile flow from the liver.",
    "Drug Reaction": "An unwanted response to a medication.",
    "Peptic ulcer diseae": "A sore that develops in the lining of the stomach or upper small intestine.",
    "AIDS": "A condition caused by advanced HIV infection that damages the immune system.",
    "Diabetes": "A condition involving problems with blood glucose regulation.",
    "Gastroenteritis": "Inflammation of the stomach and intestines.",
    "Bronchial Asthma": "A condition involving inflammation and narrowing of the airways.",
    "Hypertension": "Persistently elevated blood pressure.",
    "Migraine": "A neurological condition that can cause recurring headaches.",
    "Cervical spondylosis": "Age-related changes affecting the joints and discs in the neck.",
    "Paralysis (brain hemorrhage)": "A movement impairment that may occur following bleeding in the brain.",
    "Jaundice": "Yellowing of the skin and eyes due to increased bilirubin.",
    "Malaria": "A mosquito-borne infection caused by Plasmodium parasites.",
    "Chicken pox": "A contagious viral infection that commonly causes an itchy rash.",
    "Dengue": "A mosquito-borne viral infection.",
    "Typhoid": "A bacterial infection caused by Salmonella Typhi.",
    "hepatitis A": "A viral infection that causes inflammation of the liver.",
    "Hepatitis B": "A viral infection that affects the liver.",
    "Hepatitis C": "A viral infection that affects the liver.",
    "Hepatitis D": "A liver infection that occurs in people with hepatitis B.",
    "Hepatitis E": "A viral infection that causes liver inflammation.",
    "Alcoholic hepatitis": "Liver inflammation associated with alcohol use.",
    "Tuberculosis": "An infectious bacterial disease that most often affects the lungs.",
    "Common Cold": "A common viral infection of the upper respiratory tract.",
    "Pneumonia": "An infection that inflames the air sacs in the lungs.",
    "Dimorphic hemmorhoids(piles)": "Swollen blood vessels in or around the lower rectum and anus.",
    "Heart attack": "A medical emergency involving blocked blood flow to part of the heart.",
    "Varicose veins": "Enlarged and twisted veins, commonly in the legs.",
    "Hypothyroidism": "A condition in which the thyroid gland produces too little hormone.",
    "Hyperthyroidism": "A condition in which the thyroid gland produces too much hormone.",
    "Hypoglycemia": "A condition involving blood glucose levels that are too low.",
    "Osteoarthristis": "A joint condition involving cartilage breakdown and other joint changes.",
    "Arthritis": "A term for conditions involving joint inflammation or pain.",
    "(vertigo) Paroymsal  Positional Vertigo": "A condition that can cause brief spinning sensations after certain head movements.",
    "Acne": "A common skin condition involving blocked hair follicles.",
    "Urinary tract infection": "An infection affecting part of the urinary system.",
    "Psoriasis": "A long-term skin condition that can cause raised, scaly patches.",
    "Impetigo": "A contagious bacterial skin infection."
}


# Home page and disease prediction
@app.route("/", methods=["GET", "POST"])
def home():

    selected_symptoms = []
    predictions = []
    error = None

    if request.method == "POST":

        selected_symptoms = request.form.getlist("symptoms")

        if not selected_symptoms:
            error = "Please select at least one symptom."

        else:

            # Convert selected symptoms into model input
            input_data = pd.DataFrame(
                [[1 if symptom in selected_symptoms else 0
                  for symptom in symptom_columns]],
                columns=symptom_columns
            )

            # Predict disease probabilities
            probabilities = model.predict_proba(input_data)[0]

            classes = model.classes_

            # Select the highest probability prediction
            top_index = probabilities.argmax()

            disease = str(classes[top_index]).strip()

            # Store only one prediction
            predictions.append({
                "name": disease,
                "probability": round(
                    float(probabilities[top_index]) * 100, 2
                ),
                "description": disease_descriptions.get(
                    disease,
                    "A general description is not available."
                )
            })

    return render_template(
        "index.html",
        symptoms=symptom_columns,
        selected_symptoms=selected_symptoms,
        predictions=predictions,
        accuracy=accuracy,
        model_name=model_name,
        error=error
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )

