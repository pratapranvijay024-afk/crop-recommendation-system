import os
import gradio as gr
import joblib
import numpy as np
import pandas as pd
import py7zr

# Extract model file
with py7zr.SevenZipFile("crop_recommendation_model (1) (1).7z", mode="r") as archive:
    archive.extractall(path=".")

# Load model and feature files
model = joblib.load("crop_recommendation_model (1).pkl")
feature_columns = joblib.load("crop_feature_columns (1).pkl")
feature_ranges = joblib.load("crop_feature_ranges (1).pkl")

def predict_crop(*values):
    input_df = pd.DataFrame([values], columns=feature_columns)

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    top_indices = np.argsort(probabilities)[-3:][::-1]

    result = f"🌾 Recommended Crop: {prediction}\n\n"
    result += "🏆 Top 3 Crop Recommendations\n"

    for idx in top_indices:
        result += f"{model.classes_[idx]}: {probabilities[idx]*100:.2f}%\n"

    return result

inputs = []

for col in feature_columns:
    inputs.append(
        gr.Slider(
            minimum=float(feature_ranges[col]['min']),
            maximum=float(feature_ranges[col]['max']),
            value=float(feature_ranges[col]['mean']),
            label=col.replace('_', ' ').title()
        )
    )

demo = gr.Interface(
    fn=predict_crop,
    inputs=inputs,
    outputs=gr.Textbox(label="Crop Recommendation"),
    title="🌾 India Agricultural Crop Recommendation System",
    description="Enter soil and climate conditions to get the top 3 recommended crops."
)

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)
