from pathlib import Path
import os
import base64
import joblib
import pandas as pd
import pymysql
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
BG_IMAGE_PATH = BASE_DIR / "Gemini_Generated_Image_u5bfmlu5bfmlu5bf.png"
MODEL_PATH = BASE_DIR / "insurance_model_final.pkl"


def save_to_mysql(query: str, values: list) -> bool:
    try:
        conn = pymysql.connect(
            host=os.getenv("DB_HOST", "localhost"),
            user=os.getenv("DB_USER", "root"),
            password=os.getenv("DB_PASSWORD", ""),
            database=os.getenv("DB_NAME", "insurance_db"),
            port=int(os.getenv("DB_PORT", "3306")),
            connect_timeout=3,
        )
        with conn:
            with conn.cursor() as cursor:
                cursor.execute(query, values)
            conn.commit()
        return True
    except pymysql.MySQLError:
        return False


st.set_page_config(page_title="Vehicle Insurance Cross-Sell Predictor", layout="centered")


def set_background(image_path: Path) -> None:
    if not image_path.exists():
        return

    encoded = base64.b64encode(image_path.read_bytes()).decode()
    st.markdown(
        f"""
        <style>
        /* Full-screen background image with subtle dark tint for text contrast */
        [data-testid="stAppViewContainer"] {{
            background-image: linear-gradient(rgba(0, 0, 0, 0.48), rgba(0, 0, 0, 0.55)),
                              url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}

        /* Transparent top header bar */
        [data-testid="stHeader"] {{
            background: rgba(0, 0, 0, 0);
        }}

        /* Frosted dark card for the input form */
        [data-testid="stForm"] {{
            background-color: rgba(15, 23, 42, 0.88);
            backdrop-filter: blur(10px);
            border-radius: 14px;
            padding: 26px;
            border: 1px solid rgba(255, 255, 255, 0.18);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
        }}

        /* Keep main title on a single line */
        h1 {{
            font-size: clamp(1.35rem, 2.5vw, 2.05rem) !important;
            white-space: nowrap !important;
        }}

        /* Crisp white text for titles, labels, and markdown */
        h1, h2, h3, .stMarkdown p, label p {{
            color: #FFFFFF !important;
        }}

        /* Style interactive segmented pill buttons */
        [data-testid="stBaseButton-segmented_control"] {{
            background-color: rgba(30, 41, 59, 0.9) !important;
            color: #E2E8F0 !important;
            border: 1px solid rgba(255, 255, 255, 0.15) !important;
            transition: all 0.2s ease;
        }}
        [data-testid="stBaseButton-segmented_control"]:hover {{
            border-color: #F97316 !important;
            color: #FFFFFF !important;
        }}
        [data-testid="stBaseButton-segmented_controlActive"] {{
            background: linear-gradient(90deg, #EF4444, #F97316) !important;
            color: #FFFFFF !important;
            border-color: #FCA5A5 !important;
            font-weight: 600 !important;
        }}

        /* Style Submit Button */
        [data-testid="stFormSubmitButton"] button {{
            background: linear-gradient(90deg, #EF4444, #F97316) !important;
            color: #FFFFFF !important;
            font-weight: 700 !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 0.65rem 1rem !important;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }}
        [data-testid="stFormSubmitButton"] button:hover {{
            transform: translateY(-1px);
            box-shadow: 0 6px 20px rgba(239, 68, 68, 0.45);
        }}

        /* Style the prediction metric card */
        [data-testid="stMetric"] {{
            background-color: rgba(15, 23, 42, 0.88);
            padding: 16px 20px;
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.18);
        }}
        [data-testid="stMetricLabel"] p, [data-testid="stMetricValue"] {{
            color: #FFFFFF !important;
        }}

        /* High-contrast alert boxes for prediction status */
        [data-testid="stAlert"] {{
            background-color: rgba(15, 23, 42, 0.92) !important;
            backdrop-filter: blur(10px) !important;
            border-radius: 12px !important;
            border: 1px solid rgba(255, 255, 255, 0.22) !important;
        }}
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span,
        [data-testid="stAlert"] div {{
            color: #FFFFFF !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


set_background(BG_IMAGE_PATH)


@st.cache_resource
def load_artifacts():
    loaded = joblib.load(MODEL_PATH)
    if isinstance(loaded, dict):
        return (
            loaded["model"],
            loaded.get("features"),
            loaded.get("prem_low"),
            loaded.get("prem_high"),
        )
    return loaded, None, None, None


model, feature_order, prem_low, prem_high = load_artifacts()

# Descriptive labels for searchable code dropdowns
CHANNEL_LABELS = {
    26: "26 — Primary Agent / Branch Desk",
    152: "152 — Online / Direct Digital",
    124: "124 — Telemarketing / Phone Sales",
    156: "156 — Partner / Bancassurance",
    160: "160 — Renewal / Loyalty Channel",
    122: "122 — Regional Broker Network",
    154: "154 — Corporate Affinity",
}

REGION_LABELS = {
    28: "28 — Metro Hub (Highest Volume)",
    8: "8 — Urban Tier-1",
    46: "46 — Suburban Zone",
    41: "41 — Commercial District",
    15: "15 — Northern Cluster",
    30: "30 — Western Cluster",
    29: "29 — Southern Cluster",
}

st.title("Vehicle Insurance Cross-Sell Prediction")

with st.form("prediction_form"):
    col1, col2 = st.columns(2, gap="medium")

    with col1:
        gender = (
            st.segmented_control(
                "Gender",
                options=["👨 Male", "👩 Female"],
                default="👨 Male",
                selection_mode="single",
                width="stretch",
            )
            or "👨 Male"
        )

        driving_license = (
            st.segmented_control(
                "Has Driving License?",
                options=["✅ Yes", "❌ No"],
                default="✅ Yes",
                selection_mode="single",
                width="stretch",
            )
            or "✅ Yes"
        )

        previously_insured = (
            st.segmented_control(
                "Previously Insured (Vehicle)?",
                options=["❌ No", "✅ Yes"],
                default="❌ No",
                selection_mode="single",
                width="stretch",
            )
            or "❌ No"
        )

        region_code = st.selectbox(
            "Region Code (Type to Search)",
            options=list(range(0, 53)),
            index=28,
            format_func=lambda x: REGION_LABELS.get(x, f"Region {x}"),
        )

        age = st.slider("Customer Age (Years)", min_value=18, max_value=100, value=35)

    with col2:
        vehicle_age = (
            st.segmented_control(
                "Vehicle Age",
                options=["🆕 < 1 Year", "🚘 1-2 Year", "🕰️ > 2 Years"],
                default="🚘 1-2 Year",
                selection_mode="single",
                width="stretch",
            )
            or "🚘 1-2 Year"
        )

        vehicle_damage = (
            st.segmented_control(
                "Past Vehicle Damage?",
                options=["💥 Yes", "🛡️ No"],
                default="💥 Yes",
                selection_mode="single",
                width="stretch",
            )
            or "💥 Yes"
        )

        policy_sales_channel = st.selectbox(
            "Policy Sales Channel (Type to Search)",
            options=list(range(1, 164)),
            index=25,  # Defaults to code 26
            format_func=lambda x: CHANNEL_LABELS.get(x, f"Channel {x}"),
        )

        annual_premium = st.slider(
            "Annual Health Premium (₹)",
            min_value=2500,
            max_value=100000,
            value=30000,
            step=500,
            format="₹%d",
        )

        vintage = st.slider("Vintage (Days with Company)", min_value=10, max_value=300, value=150)

    st.write("")
    submitted = st.form_submit_button("🚀 Predict Customer Response", use_container_width=True)

if submitted:
    veh_age_map = {"🆕 < 1 Year": 0, "🚘 1-2 Year": 1, "🕰️ > 2 Years": 2}
    gender_val = 1 if "Male" in gender else 0
    dl_val = 1 if "Yes" in driving_license else 0
    prev_ins_val = 1 if "Yes" in previously_insured else 0
    veh_age_val = veh_age_map[vehicle_age]
    veh_dmg_val = 1 if "Yes" in vehicle_damage else 0

    clipped_premium = float(annual_premium)
    if prem_low is not None and prem_high is not None:
        clipped_premium = min(max(clipped_premium, prem_low), prem_high)

    input_df = pd.DataFrame(
        [
            {
                "Gender": gender_val,
                "Age": int(age),
                "Driving_License": dl_val,
                "Region_Code": float(region_code),
                "Previously_Insured": prev_ins_val,
                "Vehicle_Age": veh_age_val,
                "Vehicle_Damage": veh_dmg_val,
                "Annual_Premium": clipped_premium,
                "Policy_Sales_Channel": float(policy_sales_channel),
                "Vintage": int(vintage),
            }
        ]
    )

    if feature_order:
        input_df = input_df[feature_order]

    prob = float(model.predict_proba(input_df)[0][1])
    prediction = int(model.predict(input_df)[0])
    clamped_prob = min(max(prob, 0.0), 1.0)

    st.divider()
    st.subheader("Prediction Result")

    (res_col2,) = st.columns([1])
    with res_col2:
        if prediction == 1:
            st.success("✅ Likely Interested.")
        else:
            st.info("❌ Not Likely Interested.")

    q1 = """
        INSERT INTO cross_sell_predictions (
            gender, age, licence, region_code, prev_insured,
            vehicle_age, vehicle_damage, annual_prem, policy_sale_channel,
            vintage, response
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    values = [
        gender_val,
        int(age),
        dl_val,
        float(region_code),
        prev_ins_val,
        veh_age_val,
        veh_dmg_val,
        float(annual_premium),
        float(policy_sales_channel),
        int(vintage),
        int(prediction),
    ]

    if save_to_mysql(q1, values):
        st.success("🔔 Data saved to MySQL successfully.")
    else:
        st.info("ℹ️ Prediction complete (MySQL logging skipped in offline demo mode).")