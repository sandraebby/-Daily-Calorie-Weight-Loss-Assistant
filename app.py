# streamlit_app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Page Config ---
st.set_page_config(page_title="Daily Calorie Predictor", page_icon="🥗", layout="centered")

# --- Load Model ---
model = joblib.load("random_forest_calorie_model.pkl")

# --- Custom Style ---
st.markdown("""
    <style>
        .main { background-color: #f9f9f9; padding: 2rem; border-radius: 10px; }
        .stButton>button {
            background-color: #4CAF50;
            color: white;
            padding: 0.6em 1.5em;
            border-radius: 8px;
            font-size: 16px;
        }
        .stButton>button:hover {
            background-color: #45a049;
        }
    </style>
""", unsafe_allow_html=True)

st.title("🥗 Daily Calorie & Weight Loss Assistant")
st.markdown("Predict your daily calorie needs, calculate your BMI, and get smart food tips for weight loss.")

# --- Input Form ---
with st.form("user_form"):
    st.subheader("📋 Enter Your Information")
    
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.slider("Age", 15, 80, 25)
    height_cm = st.slider("Height (cm)", 120, 220, 170)
    weight = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=70.0)
    gpa = st.slider("GPA", 0.0, 4.0, 3.0, 0.1)
    fruit_day = st.slider("Fruit Servings per Day", 0, 10, 2)
    veggies_day = st.slider("Vegetable Servings per Day", 0, 10, 2)
    fries = st.slider("Fries per Week", 0, 14, 2)
    exercise = st.selectbox("Exercise Regularly?", ["Yes", "No"])
    healthy_meal = st.selectbox("Do You Eat Healthy Meals?", ["Yes", "No"])
    eating_out = st.selectbox("How Often Do You Eat Out?", ["Rarely", "Sometimes", "Often"])
    
    submitted = st.form_submit_button("🔍 Predict")

# --- Prediction Logic ---
if submitted:
    # --- BMI Calculation ---
    height_m = height_cm / 100
    bmi = weight / (height_m ** 2)
    st.metric("🧮 Your BMI", f"{bmi:.2f}")

    # --- Input Encoding ---
    input_data = {
        "Gender": 1 if gender == "Male" else 2,
        "GPA": gpa,
        "weight": weight * 2.20462,  # convert kg to pounds
        "fruit_day": fruit_day,
        "veggies_day": veggies_day,
        "fries": fries,
        "exercise": 1 if exercise == "Yes" else 2,
        "healthy_meal": 1 if healthy_meal == "Yes" else 2,
        "eating_out": {"Rarely": 1, "Sometimes": 2, "Often": 3}[eating_out],
    }

    # --- Build Input Frame ---
    model_features = model.feature_names_in_
    input_df = pd.DataFrame(columns=model_features)
    for col in input_df.columns:
        input_df.at[0, col] = input_data.get(col, 0)

    # --- Prediction ---
    predicted_calories = model.predict(input_df)[0]
    st.success(f"🎯 Estimated Daily Calorie Need: **{int(predicted_calories)} kcal**")

    # --- Food Recommendation Logic ---
    st.subheader("🍎 Food Suggestions for Weight Loss")

    def food_recommendation(bmi):
        if bmi >= 30:
            return [
                "🥦 Steamed vegetables",
                "🍗 Grilled chicken breast",
                "🍲 Lentil soup",
                "🍎 Fresh fruits (apple, berries)",
                "🥗 Mixed green salad with olive oil",
                "🥚 Boiled eggs"
            ]
        elif bmi >= 25:
            return [
                "🍠 Sweet potatoes",
                "🍛 Brown rice and veggies",
                "🧆 Baked tofu",
                "🍌 Bananas in moderation",
                "🥒 Cucumbers, carrots",
                "🥣 Oatmeal with flaxseed"
            ]
        else:
            return [
                "🥑 Avocado toast",
                "🍳 Scrambled eggs with spinach",
                "🍚 Quinoa bowls",
                "🫐 Greek yogurt with berries",
                "🍵 Green tea",
                "🍗 Lean meats"
            ]

    foods = food_recommendation(bmi)
    for food in foods:
        st.markdown(f"- {food}")

    st.markdown("---")
    st.info("💡 Tip: Combine healthy eating with exercise and hydration for best results.")

