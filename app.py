import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import streamlit as st

st.set_page_config(
    page_title="EV Charging TinyML - Live Predictor",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ EV Wireless Charging — TinyML PC Demo")
st.write(
    "This AI model predicts **Charging Time (minutes)**, **State of Charge"
    " (SoC %)**, and **Battery Health (SoH %)** from EV charging sensor data."
)

# 1. Generate realistic EV charging dataset (or upload CSV)
st.header("1. Load EV Charging Sensor Data")
uploaded_file = st.file_uploader(
    "Upload your own CSV (optional)", type=["csv"]
)
use_random = st.checkbox(
    "⚡ Use realistic EV charging sensor data (Best for quick demo)", value=True
)

df = None
if use_random and uploaded_file is None:
  np.random.seed(42)
  n = 300
  current_soc = np.random.uniform(
      10, 95, n
  )  # Current battery % (10% to 95%)
  voltage = 3.2 + 0.01 * current_soc + np.random.normal(0, 0.04, n)
  charging_current = np.random.uniform(1.0, 5.0, n)  # Charger current in Amps
  temp = np.random.uniform(22, 42, n)  # Battery temperature in °C
  cycles = np.random.randint(1, 500, n)  # Battery age in cycles

  # Realistic outputs:
  # Battery Health (SoH %) drops slowly with age & high temperature
  soh = 100 - (0.04 * cycles) - (0.15 * (temp - 25)) + np.random.normal(0, 1, n)
  soh = np.clip(soh, 65, 100)

  # Remaining Charging Time (minutes) depends on how empty the battery is, current, & health
  remaining_pct = 100 - current_soc
  charging_time_min = (
      (remaining_pct * 2.2) / charging_current * (100 / soh)
      + (temp - 25) * 0.2
      + np.random.normal(0, 2, n)
  )
  charging_time_min = np.clip(charging_time_min, 2, 240)

  df = pd.DataFrame({
      "current_soc_pct": np.round(current_soc, 1),
      "voltage_V": np.round(voltage, 2),
      "charging_current_A": np.round(charging_current, 2),
      "temperature_C": np.round(temp, 1),
      "battery_cycles": cycles,
      "charging_time_min": np.round(charging_time_min, 1),
      "battery_health_soh_pct": np.round(soh, 1),
  })
elif uploaded_file is not None:
  df = pd.read_csv(uploaded_file)

if df is not None:
  st.success(f"Loaded {len(df)} charging records!")
  st.dataframe(df.head(5))

  # 2. Choose what to predict
  st.header("2. Train the TinyML Model")
  target_options = [
      col
      for col in ["charging_time_min", "battery_health_soh_pct"]
      if col in df.columns
  ]
  if not target_options:
    target_options = df.select_dtypes(include=["number"]).columns.tolist()

  target = st.selectbox("What do you want the AI to predict?", target_options)
  features = [
      c
      for c in [
          "current_soc_pct",
          "voltage_V",
          "charging_current_A",
          "temperature_C",
          "battery_cycles",
      ]
      if c in df.columns and c != target
  ]

  if st.button("🚀 Train AI Model") or "trained_model" in st.session_state:
    clean_df = df[features + [target]].dropna()
    X = clean_df[features]
    y = clean_df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    st.session_state["trained_model"] = model
    st.session_state["features"] = features
    st.session_state["target"] = target

    # 3. Results on unseen data
    st.header("3. Model Accuracy (On Unseen Data)")
    m1, m2 = st.columns(2)
    m1.metric("Accuracy (R² Score)", f"{r2_score(y_test, preds)*100:.2f}%")
    m2.metric("Average Error (MAE)", f"{mean_absolute_error(y_test, preds):.2f}")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(y_test.values[:60], label="Actual", color="#1f77b4", linewidth=2)
    ax.plot(
        preds[:60],
        label="AI Predicted",
        color="#ff7f0e",
        linestyle="--",
        linewidth=2,
    )
    ax.set_xlabel("Test Sample")
    ax.set_ylabel(target)
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

    # 4. LIVE Interactive Predictor for the Dean!
    st.header("4. Live Prediction Demo (Move the Sliders!)")
    st.write(
        "Adjust the EV battery sensor values below to see the AI predict in"
        " real time:"
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    in_soc = c1.slider("Current SoC (%)", 10, 95, 40)
    in_volt = c2.slider("Voltage (V)", 3.0, 4.3, 3.7)
    in_curr = c3.slider("Charging Current (A)", 1.0, 5.0, 2.5)
    in_temp = c4.slider("Temperature (°C)", 20, 45, 30)
    in_cyc = c5.slider("Battery Age (Cycles)", 1, 500, 100)

    live_input = pd.DataFrame(
        [[in_soc, in_volt, in_curr, in_temp, in_cyc]], columns=features
    )
    live_pred = model.predict(live_input)[0]

    if target == "charging_time_min":
      st.success(
          f"⏱️ **Estimated Remaining Charging Time:** {live_pred:.1f} minutes"
      )
    else:
      st.success(f"🔋 **Estimated Battery Health (SoH):** {live_pred:.1f}%")

    # Save model
    joblib.dump(model, "ev_charging_tinyml.pkl")
    with open("ev_charging_tinyml.pkl", "rb") as f:
      st.download_button(
          "💾 Download Trained Model (.pkl)", f, "ev_charging_tinyml.pkl"
      )