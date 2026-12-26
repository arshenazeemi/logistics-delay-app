"""Delivery delay predictor built on Dataset 1.

Run from the project folder:  py -3.14 -m streamlit run app_dataset1.py
"""
import html
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "models" / "dataset1_model.joblib"

# Very large numbers are capped before the maths so it can't overflow.
# Anything this big already gives the same result, so the user is never blocked.
SAFE_LIMIT = 1e12

BLUE, RED, GREEN, GREY = "#257de0", "#ec4647", "#0aac23", "#5f6b7a"

# Every input: column name -> (label, short description from the dataset's Kaggle page)
FIELDS = {
    "traffic_congestion_level": ("Traffic congestion level",
                                 "How busy the roads are. 0 = clear, 10 = jammed."),
    "route_risk_level": ("Route risk level",
                         "How risky the route is. 0 = safe, 10 = very risky."),
    "weather_condition_severity": ("Weather severity",
                                   "How bad the weather is. 0 = calm, 1 = severe."),
    "warehouse_inventory_level": ("Warehouse inventory level",
                                  "Units of stock currently in the warehouse."),
    "loading_unloading_time": ("Loading / unloading time (hours)",
                               "Time spent loading or unloading the goods."),
    "customs_clearance_time": ("Customs clearance time",
                               "Time needed to clear customs (the dataset gives no unit)."),
    "order_fulfillment_status": ("Order fulfilment status",
                                 "Was the order fulfilled on time? 0 = no, 1 = yes."),
    "lead_time_days": ("Lead time (days)",
                       "Average days a supplier takes to deliver materials."),
    "cargo_condition_status": ("Cargo condition status",
                               "Condition of the goods from sensors. 0 = poor, 1 = good."),
    "fatigue_monitoring_score": ("Driver fatigue score",
                                 "How tired the driver is. 0 = alert, 1 = exhausted."),
}
LABELS = {column: label for column, (label, _) in FIELDS.items()}

# The three input cards: key -> (icon, title, subtitle, accent colour, columns)
GROUPS = {
    "route": ("🛣️", "Route and conditions", "Out on the road", BLUE,
              ["traffic_congestion_level", "route_risk_level", "weather_condition_severity"]),
    "warehouse": ("🏭", "Warehouse operations", "Before it leaves", "#f08c00",
                  ["warehouse_inventory_level", "loading_unloading_time",
                   "customs_clearance_time", "order_fulfillment_status"]),
    "shipment": ("📦", "Shipment and driver", "What is moving, and who drives", "#7c4ddb",
                 ["lead_time_days", "cargo_condition_status", "fatigue_monitoring_score"]),
}

st.set_page_config(page_title="Delivery Delay Predictor", page_icon="🚚", layout="wide")

# ---------- Styling ----------
card_css = "".join(
    f".st-key-{key} {{ background: #ffffff; border-top: 6px solid {colour} !important; "
    "border-radius: 16px; box-shadow: 0 6px 22px rgba(20,50,100,.08); }"
    for key, (_, _, _, colour, _) in GROUPS.items())

st.markdown(f"""
<style>
[data-testid="stAppViewContainer"] {{ background: linear-gradient(180deg, #e4eefc 0, #f7f9fc 460px); }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stWidgetLabel"] p {{ font-weight: 600; }}
.block-container {{ padding-top: 4rem; max-width: 1150px; }}
{card_css}
.hero {{ position: relative; overflow: hidden; color: #ffffff; border-radius: 20px;
         padding: 30px 160px 40px 34px; margin-bottom: 10px;box-shadow: 0 10px 30px rgba(14,61,126,.28);
         background: linear-gradient(120deg, #0b2f66, #1c63c4 60%, #3aa0f0); }}
.hero h1 {{ color: #ffffff; margin: 0; padding: 0; font-size: 2.2rem; }}
.hero p {{ margin: 6px 0 16px; opacity: .92; }}
.chip {{ display: inline-block; background: rgba(255,255,255,.18); border-radius: 20px;
         padding: 4px 14px; margin: 0 8px 6px 0; font-size: .85rem; }}
.truck {{ position: absolute; right: 36px; bottom: 6px; font-size: 5.5rem; transform: scaleX(-1); }}
.road {{ position: absolute; left: 0; right: 0; bottom: 14px; height: 3px;
         background: repeating-linear-gradient(90deg, rgba(255,255,255,.55) 0 26px, transparent 26px 46px); }}
@media (max-width: 1000px) {{ .truck {{ display: none; }} .hero {{ padding-right: 34px; }} }}
.head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 12px; color: #191919; margin-bottom: 12px; }}
.head > div:last-child {{ flex: 1 1 130px; }}
.badge {{ font-size: 1.5rem; width: 46px; height: 46px; border-radius: 12px; flex: 0 0 46px;
          display: flex; align-items: center; justify-content: center; }}
.sub {{ color: {GREY}; font-size: .88rem; }}
.result {{ border: 1px solid rgba(11,11,11,.08); border-radius: 18px; padding: 20px 22px;
           background: #ffffff; box-shadow: 0 6px 22px rgba(20,50,100,.08); margin-bottom: 14px; }}
.verdict {{ border-radius: 12px; padding: 10px 14px; text-align: center;
            font-size: 1.25rem; font-weight: 700; line-height: 1.3; }}
.centre {{ text-align: center; }}
.gauge {{ display: block; width: 100%; max-width: 330px; margin: 14px auto 6px; }}
.title {{ font-size: 1.1rem; font-weight: 700; color: #191919; }}
.row {{ display: flex; align-items: center; gap: 10px; margin-top: 9px; font-size: .86rem; color: #191919; }}
.name {{ flex: 0 0 40%; text-align: right; line-height: 1.25; }}
.track {{ flex: 1; position: relative; height: 14px; border-radius: 4px;
          background: linear-gradient(#666666, #666666) center / 1px 100% no-repeat #eef1f6; }}
.bar {{ position: absolute; top: 0; height: 14px; min-width: 2px; }}
.num {{ flex: 0 0 58px; color: {GREY}; font-variant-numeric: tabular-nums; }}
.key {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; }}
</style>
<div class="hero">
<h1>Delivery Delay Predictor</h1>
<p>Describe a shipment and see whether it is likely to arrive late.</p>
<span class="chip">📊 32,065 hourly records</span>
<span class="chip">🧮 10 inputs</span>
<span class="chip">🤖 Logistic regression</span>
<div class="road"></div>
<div class="truck">🚚</div>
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
    st.header("⚙️ Settings")
    balanced = st.toggle(
        "Balanced class weights",
        help="Off: a realistic chance of being late. On: late and on-time deliveries count equally.")
    st.button("↺ Reset to typical values", on_click=reset_inputs, width="stretch")
    st.caption("Logistic regression trained on Dataset 1 (hourly logistics records). "
               "A delivery counts as late when its delivery time deviation is above 0 hours.")

# ---------- Inputs: no minimum or maximum, any number is accepted ----------
st.markdown("### Shipment details")
for column_box, (key, (icon, title, subtitle, colour, columns)) in zip(st.columns(3), GROUPS.items()):
    with column_box.container(border=True, height="stretch", key=key):
        st.markdown(f'<div class="head"><div class="badge" style="background:{colour}1f">{icon}</div>'
                    f'<div><b>{title}</b><div class="sub">{subtitle}</div></div></div>',
                    unsafe_allow_html=True)
        for column in columns:
            label, description = FIELDS[column]
            s = stats[column]
            # A small gap keeps each description next to its own box
            with st.container(gap="xxsmall"):
                st.number_input(label, key=column, step=1.0 if s["max"] > 2 else 0.1, format="%.10g",
                                help=f"Values in the data: {s['min']:.2f} to {s['max']:.2f}")
                st.caption(description)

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

# Colours of the verdict banner and the gauge
if late:
    icon, verdict, colour, soft, dark = "⚠️", "Likely LATE", RED, "#fdecec", "#a92b2c"
else:
    icon, verdict, colour, soft, dark = "✅", "Likely ON TIME", GREEN, "#e6f6e8", "#06701a"

st.markdown("### Result")
left, right = st.columns([5, 7])

with left:
    # Half-circle gauge. The black line marks the reference value.
    arc = "M 20 100 A 80 80 0 0 1 180 100"
    angle = math.pi * (1 - reference)
    x1, y1 = 100 + 68 * math.cos(angle), 100 - 68 * math.sin(angle)
    x2, y2 = 100 + 92 * math.cos(angle), 100 - 92 * math.sin(angle)
    st.markdown(
        f'<div class="result"><div class="verdict" style="background:{soft}; color:{dark}">{icon} {verdict}</div>'
        '<svg class="gauge" viewBox="0 0 200 118">'
        f'<path d="{arc}" fill="none" stroke="#e8edf5" stroke-width="20"/>'
        f'<path d="{arc}" fill="none" stroke="{colour}" stroke-width="20" pathLength="100" '
        f'stroke-dasharray="{probability * 100:.2f} 100"/>'
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#191919" stroke-width="2.5"/>'
        f'<text x="100" y="98" text-anchor="middle" font-size="27" font-weight="700" fill="#191919">{html.escape(shown)}</text>'
        f'<text x="20" y="116" text-anchor="middle" font-size="9" fill="{GREY}">0%</text>'
        f'<text x="180" y="116" text-anchor="middle" font-size="9" fill="{GREY}">100%</text>'
        '</svg>'
        f'<div class="sub centre">{measure}<br>{reference_text}</div></div>',
        unsafe_allow_html=True)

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
        '<div class="result"><div class="title">What moved the result</div>'
        f'<div class="sub"><span class="key" style="background:{BLUE}"></span>Towards on time'
        f'<span class="key" style="background:{RED}; margin-left:16px"></span>Towards late</div>'
        f'{bars}<div class="sub" style="margin-top:10px">Effect compared with an average shipment '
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
