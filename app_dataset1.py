"""Delivery delay predictor built on Dataset 1.

Run from the project folder:  py -3.14 -m streamlit run app_dataset1.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "models" / "dataset1_model.joblib"

# Very large numbers are capped before the maths so it can't overflow.
# Anything this big already gives the same result, so the user is never blocked.
SAFE_LIMIT = 1e12

BLUE, RED, GREEN, CRITICAL, GREY = "#257de0", "#ec4647", "#0aac23", "#dc3c3d", "#666666"

# Input boxes grouped into three cards: {column name: label}
GROUPS = {
    "🛣️ Route and conditions": {
        "traffic_congestion_level": "Traffic congestion level",
        "route_risk_level": "Route risk level",
        "weather_condition_severity": "Weather severity",
    },
    "🏭 Warehouse operations": {
        "warehouse_inventory_level": "Warehouse inventory level",
        "loading_unloading_time": "Loading / unloading time (hours)",
        "customs_clearance_time": "Customs clearance time (hours)",
        "order_fulfillment_status": "Order fulfilment status",
    },
    "📦 Shipment and driver": {
        "lead_time_days": "Lead time (days)",
        "cargo_condition_status": "Cargo condition status",
        "fatigue_monitoring_score": "Driver fatigue score",
    },
}
LABELS = {column: label for fields in GROUPS.values() for column, label in fields.items()}

st.set_page_config(page_title="Delivery Delay Predictor", page_icon="🚚", layout="wide")

st.markdown(f"""
<style>
.block-container {{ padding-top: 4.5rem; max-width: 1150px; }}
.hero {{ background: linear-gradient(120deg, #0e3d7e, {BLUE}); color: #ffffff;
         padding: 28px 32px; border-radius: 16px; margin-bottom: 18px; }}
.hero h1 {{ color: #ffffff; margin: 0; padding: 0; font-size: 2.1rem; }}
.hero p {{ margin: 6px 0 0; opacity: .9; }}
.result {{ border: 1px solid rgba(11,11,11,.10); border-radius: 16px; padding: 22px 24px;
           background: #ffffff; box-shadow: 0 4px 18px rgba(11,11,11,.06); }}
.verdict {{ font-size: 1.3rem; font-weight: 700; color: #191919; white-space: nowrap; }}
.big {{ font-size: 2.8rem; font-weight: 700; line-height: 1.15; color: #191919; margin-top: 8px;
        white-space: nowrap; }}
.sub {{ color: {GREY}; font-size: .92rem; }}
.meter {{ position: relative; height: 14px; border-radius: 7px; background: #cce3fd; margin: 18px 0 6px; }}
.fill {{ height: 14px; border-radius: 7px; background: {BLUE}; }}
.mark {{ position: absolute; top: -5px; width: 3px; height: 24px; background: #191919; }}
.row {{ display: flex; align-items: center; gap: 10px; margin-top: 8px; font-size: .86rem; color: #191919; }}
.name {{ flex: 0 0 40%; text-align: right; line-height: 1.25; }}
.track {{ flex: 1; position: relative; height: 14px; border-radius: 4px;
          background: linear-gradient(#666666, #666666) center / 1px 100% no-repeat #efefef; }}
.bar {{ position: absolute; top: 0; height: 14px; min-width: 2px; }}
.num {{ flex: 0 0 58px; color: {GREY}; font-variant-numeric: tabular-nums; }}
.key {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; }}
</style>
<div class="hero">
  <h1>🚚 Delivery Delay Predictor</h1>
  <p>Enter the shipment details to estimate whether it will arrive late.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("Model file not found. Run `py -3.14 scripts/train_dataset1.py` first.")
    st.stop()

bundle = load_model()
features, stats = bundle["features"], bundle["stats"]

# Start every box at the typical (median) value from the data
for column in features:
    st.session_state.setdefault(column, round(stats[column]["median"], 2))


def reset_inputs():
    for column in features:
        st.session_state[column] = round(stats[column]["median"], 2)


with st.sidebar:
    st.header("Settings")
    balanced = st.toggle(
        "Balanced class weights",
        help="Off: a realistic chance of being late. On: late and on-time deliveries count equally.")
    st.button("Reset to typical values", on_click=reset_inputs, width="stretch")
    st.caption("Logistic regression trained on Dataset 1 (hourly logistics records). "
               "A delivery counts as late when its delivery time deviation is above 0 hours.")

# ---------- Inputs: no minimum or maximum, any number is accepted ----------
for card, (title, fields) in zip(st.columns(3), GROUPS.items()):
    with card.container(border=True, height="stretch"):
        st.markdown(f"**{title}**")
        for column, label in fields.items():
            s = stats[column]
            st.number_input(label, key=column, step=1.0 if s["max"] > 2 else 0.1, format="%.10g",
                            help=f"Values in the data: {s['min']:.2f} to {s['max']:.2f}")

# ---------- Prediction ----------
values = np.array([st.session_state[c] for c in features], dtype=float)
row = pd.DataFrame([np.clip(values, -SAFE_LIMIT, SAFE_LIMIT)], columns=features)

name = "balanced" if balanced else "standard"
model, metrics = bundle["models"][name], bundle["metrics"][name]
probability = float(model.predict_proba(row)[0, 1])
late = probability >= 0.5

if probability > 0.999:
    shown = ">99.9%"
elif probability < 0.001:
    shown = "<0.1%"
else:
    shown = f"{probability:.1%}"

if balanced:
    reference, reference_text, measure = 0.5, "Black line: 50% cut-off", "balanced late score"
else:
    reference = bundle["late_rate"]
    reference_text = f"Black line: average shipment ({reference:.1%} late)"
    measure = "estimated chance of arriving late"

icon, verdict, colour = ("⚠️", "Likely LATE", CRITICAL) if late else ("✅", "Likely ON TIME", GREEN)

st.markdown("### Result")
left, right = st.columns([5, 7])

with left:
    st.markdown(f"""
<div class="result" style="border-top: 6px solid {colour};">
  <div class="verdict">{icon} {verdict}</div>
  <div class="big">{shown}</div>
  <div class="sub">{measure}</div>
  <div class="meter"><div class="fill" style="width:{probability * 100:.2f}%"></div>
       <div class="mark" style="left:{reference * 100:.2f}%"></div></div>
  <div class="sub">{reference_text}</div>
</div>
""", unsafe_allow_html=True)

# How much each input moved the result, compared with an average shipment
scaler, regression = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
effect = regression.coef_[0] * scaler.transform(row)[0]
effects = pd.DataFrame({
    "Feature": [LABELS[c] for c in features],
    "Effect": effect,
    "Direction": np.where(effect >= 0, "Towards late", "Towards on time"),
})
# A fixed minimum scale, so that tiny effects look tiny
edge = max(0.5, float(np.abs(effect).max()) * 1.1)

with right:
    # Bars grow left (towards on time) or right (towards late) from the middle line
    bars = ""
    for label, value in zip(effects["Feature"], effects["Effect"]):
        width = abs(value) / edge * 50
        side = f"left:50%; background:{RED}; border-radius:0 4px 4px 0" if value >= 0 else \
               f"right:50%; background:{BLUE}; border-radius:4px 0 0 4px"
        bars += (f'<div class="row" title="{label}: {value:+.4g}">'
                 f'<div class="name">{label}</div>'
                 f'<div class="track"><div class="bar" style="width:{width:.2f}%; {side}"></div></div>'
                 f'<div class="num">{format(value, "+.3f" if abs(value) < 1000 else "+.1e")}</div></div>')

    st.markdown(
        '<div class="result"><div class="verdict" style="font-size:1.1rem">What moved the result</div>'
        f'<div class="sub"><span class="key" style="background:{BLUE}"></span>Towards on time'
        f'<span class="key" style="background:{RED}; margin-left:16px"></span>Towards late</div>'
        f'{bars}<div class="sub" style="margin-top:8px">Effect compared with an average shipment '
        '(log-odds). Short bars mean the input barely matters.</div></div>',
        unsafe_allow_html=True)

outside = [LABELS[c] for c, v in zip(features, values)
           if not stats[c]["min"] <= v <= stats[c]["max"]]
if outside:
    st.info("Outside the range seen in the data, so this is an extrapolation: "
            + ", ".join(outside) + ".")

with st.expander("How reliable is this model?"):
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    b.metric("Always 'late' accuracy", f"{bundle['baseline_accuracy']:.3f}")
    c.metric("AUC (0.5 = guessing)", f"{metrics['auc']:.3f}")
    d.metric("On-time deliveries found", f"{metrics['recall_on_time']:.0%}")
    st.write("The features in Dataset 1 carry almost no information about delays. "
             "Logistic regression, decision tree, random forest and XGBoost all performed "
             "at about the level of guessing.")
    st.dataframe(effects, hide_index=True, width="stretch")
