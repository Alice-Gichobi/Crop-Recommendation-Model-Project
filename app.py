"""Crop recommendation dashboard.

Run with:  streamlit run app.py
Needs crop_model.joblib in the same folder (created by the last sections of
Crop_Recommendation_Final.ipynb).
"""
import html
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_FILE = Path(__file__).with_name("crop_model.joblib")

# name shown to the user, and a short hint about the unit
LABELS = {
    "Nitrogen": ("Nitrogen (N)", "as in the dataset"),
    "phosphorus": ("Phosphorus (P)", "as in the dataset"),
    "potassium": ("Potassium (K)", "as in the dataset"),
    "temperature": ("Temperature", "degrees Celsius"),
    "humidity": ("Humidity", "percent"),
    "ph": ("Soil pH", "0 to 14"),
    "rainfall": ("Rainfall", "millimetres"),
}
DISPLAY_NAMES = {
    "kidneybeans": "Kidney beans",
    "mothbeans": "Moth beans",
    "pigeonpeas": "Pigeon peas",
    "mungbean": "Mung bean",
    "blackgram": "Black gram",
}
# The notebook encodes the crop names as numbers 0 to 21 in alphabetical order
CROP_ORDER = ["apple", "banana", "blackgram", "chickpea", "coconut", "coffee", "cotton", "grapes", "jute",
              "kidneybeans", "lentil", "maize", "mango", "mothbeans", "mungbean", "muskmelon", "orange",
              "papaya", "pigeonpeas", "pomegranate", "rice", "watermelon"]
FIXED_BOUNDS = {"ph": (0.0, 14.0), "humidity": (0.0, 100.0), "temperature": (-10.0, 60.0)}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bitter:wght@500;700&family=Public+Sans:wght@400;500;600&display=swap');
.stApp { background: #F3F6F5; }
html, body, .stApp, .stMarkdown, label, p, li, td, th { font-family: 'Public Sans', 'Segoe UI', sans-serif; color: #12302C; }
h1, h2, h3 { font-family: 'Bitter', Georgia, serif !important; color: #12302C; }
.result { background: #FFFFFF; border: 1px solid #D3DEDB; border-left: 8px solid #1C6B63; border-radius: 6px; padding: 1.4rem 1.6rem; margin-bottom: 1rem; }
.result .kicker { color: #5A6F6B; font-size: 0.95rem; margin: 0; }
.result .crop { font-family: 'Bitter', Georgia, serif; font-size: 2.6rem; font-weight: 700; line-height: 1.15; margin: 0.1rem 0 0.2rem 0; color: #12302C; }
.result .strength { margin: 0 0 1rem 0; color: #12302C; font-weight: 600; }
.bar-row { display: grid; grid-template-columns: 9rem 1fr 4rem; align-items: center; gap: 0.75rem; margin: 0.35rem 0; }
.bar-track { background: #E3EBE9; border-radius: 3px; height: 0.9rem; }
.bar-fill { background: #1C6B63; height: 100%; border-radius: 3px; }
.bar-row.first .bar-fill { background: #D6A32B; }
.bar-pct { text-align: right; font-variant-numeric: tabular-nums; }
table.fit { border-collapse: collapse; width: 100%; background: #FFFFFF; }
table.fit th, table.fit td { border-bottom: 1px solid #D3DEDB; padding: 0.45rem 0.6rem; text-align: left; }
table.fit th { color: #5A6F6B; font-weight: 600; }
.ok { color: #1C6B63; font-weight: 600; }
.off { color: #B4452F; font-weight: 600; }
.note { color: #5A6F6B; font-size: 0.92rem; }
@media (max-width: 640px) { .bar-row { grid-template-columns: 6.5rem 1fr 3.5rem; } .result .crop { font-size: 2rem; } }
</style>
"""


# ---------- plain helper functions (no Streamlit calls) ----------

def class_to_crop(label):
    """Turn a model class (a number 0 to 21, or already a crop name) into the crop name."""
    if isinstance(label, (int, np.integer)):
        return CROP_ORDER[int(label)]
    return str(label)


def crop_name(label):
    label = class_to_crop(label)
    return DISPLAY_NAMES.get(label, str(label).capitalize())


def bounds_for(feature, stats):
    """Allowed input range for a factor: fixed for pH, humidity and temperature, otherwise 0 to twice the data maximum."""
    if feature in FIXED_BOUNDS:
        return FIXED_BOUNDS[feature]
    return 0.0, float(max(stats.loc[feature, "max"] * 2, 1.0))


def rank_crops(art, values, top_n=3):
    """Return [(crop, probability %), ...] for one set of conditions, best first."""
    row = pd.DataFrame([values])[art["features"]]
    probs = art["model"].predict_proba(row)[0]
    best = np.argsort(probs)[::-1][:top_n]
    return [(class_to_crop(art["model"].classes_[i]), float(probs[i]) * 100) for i in best]


def strength_label(p, runner_up_p):
    if p >= 80:
        return "Strong match"
    if p >= 50:
        return "Likely match" if p - runner_up_p >= 15 else "Close call: discuss the top two"
    return "Weak match: several crops fit these conditions"


def fit_rows(art, crop, values):
    """Compare each entered value with the usual range (5th to 95th percentile) of the recommended crop."""
    rows = []
    for f in art["features"]:
        lo, hi = art["crop_ranges"][crop][f]
        v = values[f]
        status = "inside the usual range" if lo <= v <= hi else ("below the usual range" if v < lo else "above the usual range")
        rows.append({"factor": LABELS.get(f, (f, ""))[0], "value": v, "lo": lo, "hi": hi, "status": status, "ok": lo <= v <= hi})
    return rows


def outside_data(art, values):
    """Names of factors whose value is outside anything the model was trained on."""
    stats = art["feature_stats"]
    return [LABELS.get(f, (f, ""))[0] for f in art["features"] if values[f] < stats.loc[f, "min"] or values[f] > stats.loc[f, "max"]]


def result_card(ranked):
    top, p = ranked[0]
    runner = ranked[1][1] if len(ranked) > 1 else 0.0
    bars = ""
    for i, (c, prob) in enumerate(ranked):
        cls = "bar-row first" if i == 0 else "bar-row"
        bars += (f'<div class="{cls}"><span>{html.escape(crop_name(c))}</span>'
                 f'<div class="bar-track"><div class="bar-fill" style="width:{max(prob, 1):.1f}%"></div></div>'
                 f'<span class="bar-pct">{prob:.1f}%</span></div>')
    return (f'<div class="result"><p class="kicker">Best match for these conditions</p>'
            f'<p class="crop">{html.escape(crop_name(top))}</p>'
            f'<p class="strength">{html.escape(strength_label(p, runner))}</p>{bars}</div>')


def fit_table_html(rows):
    body = ""
    for r in rows:
        cls = "ok" if r["ok"] else "off"
        body += (f'<tr><td>{html.escape(r["factor"])}</td><td>{r["value"]:.1f}</td>'
                 f'<td>{r["lo"]:.1f} to {r["hi"]:.1f}</td><td class="{cls}">{r["status"]}</td></tr>')
    return ('<table class="fit"><thead><tr><th>Factor</th><th>Your value</th><th>Usual range for this crop</th>'
            f'<th>Result</th></tr></thead><tbody>{body}</tbody></table>')


@st.cache_resource
def load_artifacts():
    if not MODEL_FILE.exists():
        return None
    return joblib.load(MODEL_FILE)


# ---------- page ----------

def main():
    st.set_page_config(page_title="Crop recommender", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    art = load_artifacts()
    if art is None:
        st.error("The model file crop_model.joblib was not found. Run all cells of Crop_Recommendation_Final.ipynb "
                 "to create it, then place it in the same folder as app.py.")
        st.stop()

    features = art["features"]
    stats = art["feature_stats"]

    st.title("Crop recommender")
    st.write("Enter soil and weather measurements to see which crops they suit best.")

    tab_rec, tab_prof, tab_perf, tab_about = st.tabs(["Recommend", "Crop profiles", "Model performance", "About"])

    with tab_rec:
        left, right = st.columns([2, 3], gap="large")
        with left:
            with st.form("conditions"):
                st.subheader("Your conditions")
                values = {}
                for f in features:
                    label, hint = LABELS.get(f, (f, ""))
                    lo, hi = bounds_for(f, stats)
                    default = float(min(max(float(stats.loc[f, "50%"]), lo), hi))
                    values[f] = st.number_input(label, min_value=float(lo), max_value=float(hi), value=default,
                                                step=0.1, help=hint or None)
                submitted = st.form_submit_button("Recommend crop")
            if submitted:
                st.session_state["values"] = values

        with right:
            chosen = st.session_state.get("values")
            if chosen is None:
                st.subheader("No recommendation yet")
                st.write("Fill in the seven values on the left and select Recommend crop. "
                         "The form starts at the middle values of the training data.")
            else:
                ranked = rank_crops(art, chosen)
                st.markdown(result_card(ranked), unsafe_allow_html=True)
                outside = outside_data(art, chosen)
                if outside:
                    st.warning("These values are outside anything the model was trained on: "
                               + ", ".join(outside) + ". Treat the result with caution.")
                st.subheader(f"Do your conditions suit {crop_name(ranked[0][0])}?")
                st.markdown(fit_table_html(fit_rows(art, ranked[0][0], chosen)), unsafe_allow_html=True)
                st.markdown('<p class="note">The usual range is the middle 90% of the records for this crop in the training data. '
                            'Use this as decision support alongside an extension officer, not instead of one.</p>',
                            unsafe_allow_html=True)

    with tab_prof:
        st.subheader("What each crop prefers")
        pick = st.selectbox("Crop", sorted(art["crop_ranges"]), format_func=crop_name)
        rows = [{"Factor": LABELS.get(f, (f, ""))[0],
                 "Usual low (5th percentile)": round(art["crop_ranges"][pick][f][0], 1),
                 "Average": float(art["crop_profile"].loc[pick, f]),
                 "Usual high (95th percentile)": round(art["crop_ranges"][pick][f][1], 1)} for f in features]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.subheader("Average conditions for all crops")
        profile = art["crop_profile"].copy()
        profile.index = [crop_name(c) for c in profile.index]
        profile.columns = [LABELS.get(c, (c, ""))[0] for c in profile.columns]
        st.dataframe(profile, use_container_width=True)

    with tab_perf:
        m = art["final_test_metrics"]
        st.subheader(f"Model in use: {art['model_name']}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test accuracy", f"{m['accuracy']:.1f}%")
        c2.metric("Precision (macro)", f"{m['precision']:.3f}")
        c3.metric("Recall (macro)", f"{m['recall']:.3f}")
        c4.metric("F1 (macro)", f"{m['f1']:.3f}")
        st.caption(f"Scores come from {art['n_test']} held-out test records (the model was trained on {art['n_train']}). "
                   f"The dashboard model is retrained on all {art['n_records']} records with the same settings.")
        st.subheader("All six models on the test set")
        st.dataframe(art["test_table"].round(3), hide_index=True, use_container_width=True)
        st.subheader("Cross-validation (5 folds, repeated 3 times)")
        st.dataframe(art["cv_table"].round(3), use_container_width=True)
        st.subheader("Which factors matter most")
        imp = art["importance"].set_index("Factor")["Share (%)"]
        st.bar_chart(imp)
        st.caption(f"Share of total importance in the {art['importance_source']} model.")

    with tab_about:
        st.subheader("About this tool")
        st.write("This prototype recommends a crop from seven measurements: nitrogen, phosphorus, potassium, "
                 "temperature, humidity, soil pH and rainfall. It was built for a Zetech University system proposal, "
                 "with Agri-Smart Cooperative as the case study.")
        st.write("The model learned from an open crop recommendation dataset of "
                 f"{art['n_records']:,} records covering {len(art['crop_ranges'])} crops. The data has no location "
                 "information, so the recommendation says which crop's usual conditions best match the values entered, "
                 "not what is grown in any particular place.")
        st.write("It has not been validated on field data from the cooperative. Treat every result as a starting point "
                 "for a conversation with an extension officer.")


if __name__ == "__main__":
    main()
