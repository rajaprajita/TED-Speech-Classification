
import streamlit as st
import joblib
import html
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="TED Speech Studio",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. LOAD TRAINED MODEL
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "ted_speech_svm_pipeline.joblib"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at: {MODEL_PATH}"
        )
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()


# =====================================================
# 3. SESSION STATE
# =====================================================

if "speech_input" not in st.session_state:
    st.session_state.speech_input = ""

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None


def clear_speech():
    st.session_state.speech_input = ""
    st.session_state.last_prediction = None


def clear_history():
    st.session_state.prediction_history = []
    st.session_state.last_prediction = None


# =====================================================
# 4. CATEGORY INFORMATION
# =====================================================

categories = {
    "Business": {
        "emoji": "💼",
        "description": "Leadership, entrepreneurship, marketing and business strategies.",
        "color": "#F1A65A"
    },
    "Education": {
        "emoji": "📚",
        "description": "Learning, teaching, knowledge and educational development.",
        "color": "#8B85D8"
    },
    "Environment": {
        "emoji": "🌿",
        "description": "Climate change, sustainability and environmental protection.",
        "color": "#6BA887"
    },
    "Health": {
        "emoji": "❤️",
        "description": "Healthcare, physical wellness and medical innovation.",
        "color": "#DF7D82"
    },
    "Psychology": {
        "emoji": "🧠",
        "description": "Human behaviour, emotions and mental processes.",
        "color": "#B18BCB"
    },
    "Technology": {
        "emoji": "💻",
        "description": "Artificial intelligence, computers and digital innovation.",
        "color": "#65A7C9"
    }
}


# =====================================================
# 5. CUSTOM CSS
# =====================================================

st.html("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700;800&display=swap');

:root {
    --background: #F8F5EF;
    --surface: #FFFFFF;
    --ink: #28272D;
    --muted: #85818A;
    --coral: #E8785C;
    --coral-light: #FCEAE4;
    --border: #EAE5DC;
}

.stApp {
    background: var(--background);
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, p, label {
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: #EFEAE1;
    border-right: 1px solid #E2DCD2;
}

[data-testid="stSidebar"] * {
    color: #333139;
}

[data-testid="stSidebar"] h2 {
    font-family: 'Playfair Display', serif;
}

.hero {
    padding: 35px 10px 40px;
}

.eyebrow {
    color: #D16B51;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.hero h1 {
    font-family: 'Playfair Display', serif;
    color: #28272D;
    font-size: 52px;
    line-height: 1.15;
    margin: 12px 0;
}

.hero p {
    color: #77727B;
    font-size: 16px;
}

.hero-decoration {
    color: #E8785C;
    font-size: 42px;
}

.section-heading {
    font-family: 'Playfair Display', serif;
    font-size: 27px;
    color: #28272D;
    margin-bottom: 6px;
}

.section-description {
    color: #85818A;
    font-size: 14px;
    margin-bottom: 22px;
}

.workspace {
    background: #FFFFFF;
    border: 1px solid #EAE5DC;
    border-radius: 20px;
    padding: 25px;
    box-shadow: 0 8px 30px rgba(50, 40, 30, 0.04);
}

.stTextArea textarea {
    background: #FCFBF8 !important;
    color: #28272D !important;
    border: 1px solid #E5DED3 !important;
    border-radius: 14px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 15px !important;
}

.stTextArea textarea:focus {
    border: 1px solid #E8785C !important;
    box-shadow: 0 0 0 2px #E8785C22 !important;
}

.stTextArea textarea::placeholder {
    color: #A7A1A0 !important;
}

.stButton > button {
    border-radius: 11px;
    min-height: 45px;
    font-family: 'DM Sans', sans-serif;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button[kind="primary"] {
    background: #E8785C;
    border: 1px solid #E8785C;
    color: white;
}

.stButton > button[kind="primary"]:hover {
    background: #D9664B;
    border-color: #D9664B;
    box-shadow: 0 5px 15px #E8785C33;
}

.stButton > button[kind="secondary"] {
    background: white;
    border: 1px solid #E5DED3;
    color: #49454D;
}

.result-card {
    background: #28272D;
    border-radius: 20px;
    padding: 30px;
    margin-top: 25px;
    color: white;
    border-left: 5px solid #E8785C;
}

.result-label {
    color: #F3AD98;
    letter-spacing: 2px;
    font-size: 11px;
    font-weight: 700;
}

.result-category {
    font-family: 'Playfair Display', serif;
    color: white;
    font-size: 35px;
    margin: 10px 0;
}

.result-description {
    color: #D0CBD0;
    font-size: 14px;
}

.category-card {
    background: white;
    border: 1px solid #EAE5DC;
    border-radius: 16px;
    padding: 20px;
    min-height: 190px;
    margin-bottom: 14px;
    transition: 0.2s;
}

.category-card:hover {
    border-color: #E8785C;
    transform: translateY(-3px);
    box-shadow: 0 8px 20px #3B302014;
}

.category-icon {
    font-size: 27px;
    margin-bottom: 12px;
}

.category-title {
    font-size: 16px;
    font-weight: 700;
    color: #302D34;
}

.category-description {
    color: #85818A;
    font-size: 12px;
    line-height: 1.7;
    margin-top: 8px;
}

.history-card {
    background: white;
    border: 1px solid #EAE5DC;
    border-radius: 12px;
    padding: 17px;
    margin-bottom: 10px;
}

.history-category {
    color: #D16B51;
    font-weight: 700;
    font-size: 14px;
}

.history-text {
    color: #77727B;
    font-size: 13px;
    margin-top: 8px;
}

.stat-card {
    background: white;
    border: 1px solid #EAE5DC;
    border-radius: 14px;
    padding: 18px;
    text-align: center;
}

.stat-number {
    color: #E8785C;
    font-size: 25px;
    font-weight: 700;
}

.stat-label {
    color: #85818A;
    font-size: 12px;
}

.footer {
    text-align: center;
    color: #969099;
    font-size: 12px;
    padding: 30px 10px;
}

hr {
    border-color: #EAE5DC;
}

</style>
""")


# =====================================================
# 6. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <div style="padding:15px 0 20px;">
        <div style="font-size:30px;">🎙️</div>
        <h2 style="font-size:25px;">Speech Studio</h2>
        <p style="color:#88818A;font-size:13px;">
            Intelligent speech analysis
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### 📊 Model Overview")

    st.markdown("**Algorithm**")
    st.write("Support Vector Machine")

    st.markdown("**Feature Extraction**")
    st.write("TF-IDF Vectorization")

    st.markdown("**Classification Categories**")
    st.write("6 categories")

    st.markdown("**Test Accuracy**")
    st.write("66.7%")

    st.caption(
        "Based on a 12-sample leakage-free test set. "
        "This is a small evaluation dataset."
    )

    st.divider()

    st.markdown("### 🛠️ Technology Stack")

    st.write("🐍 Python")
    st.write("📦 Scikit-learn")
    st.write("📊 Pandas")
    st.write("🖥️ Streamlit")

    st.divider()

    st.success("Model loaded successfully")


# =====================================================
# 7. HERO SECTION
# =====================================================

st.html("""
<div class="hero">

    <div class="eyebrow">
        MACHINE LEARNING PROJECT &nbsp; / &nbsp; NLP
    </div>

    <div class="hero-decoration">🎙️</div>

    <h1>TED Speech<br>Classification Studio.</h1>

    <p>
        Every speech has a story. Discover its category
        through intelligent text classification.
    </p>

</div>
""")


st.divider()


# =====================================================
# 8. SPEECH ANALYSIS WORKSPACE
# =====================================================

st.html("""
<div style="padding:20px 0 10px;">

    <div class="eyebrow">01 — ANALYSIS WORKSPACE</div>

    <div class="section-heading">
        Explore a speech
    </div>

    <div class="section-description">
        Paste a TED speech and our trained machine learning
        model will identify its most likely category.
    </div>

</div>
""")

st.html('<div class="workspace">')

speech = st.text_area(
    "Enter speech",
    placeholder=(
        "Start typing or paste your TED speech here...\n\n"
        "Example: Technology is changing the way we learn, "
        "communicate and understand the world."
    ),
    height=220,
    label_visibility="collapsed",
    key="speech_input"
)

word_count = len(speech.split()) if speech.strip() else 0

char_count = len(speech)

col_info1, col_info2 = st.columns(2)

with col_info1:
    st.caption(f"📝 {word_count} words")

with col_info2:
    st.caption(f"Characters: {char_count}")

col1, col2, col3 = st.columns([1.5, 1, 3])

with col1:
    predict = st.button(
        "✦  Analyze Speech",
        type="primary",
        use_container_width=True
    )

with col2:
    st.button(
        "Clear Text",
        on_click=clear_speech,
        use_container_width=True
    )

st.html("</div>")


# =====================================================
# 9. PREDICTION LOGIC
# =====================================================

if predict:

    if not speech.strip():

        st.warning("Please enter a speech before analyzing.")

    else:

        try:

            prediction = str(model.predict([speech])[0])

            if prediction not in categories:
                st.error("The model returned an unexpected category.")
            else:

                st.session_state.last_prediction = prediction

                st.session_state.prediction_history.insert(
                    0,
                    {
                        "speech": speech,
                        "category": prediction,
                        "words": word_count
                    }
                )

                st.session_state.prediction_history = (
                    st.session_state.prediction_history[:10]
                )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# =====================================================
# 10. PREDICTION RESULT
# =====================================================

if st.session_state.last_prediction:

    prediction = st.session_state.last_prediction

    details = categories[prediction]

    st.html(f"""
    <div class="result-card">

        <div class="result-label">
            02 — CLASSIFICATION RESULT
        </div>

        <div class="result-category">
            {details['emoji']} {html.escape(prediction)}
        </div>

        <div class="result-description">
            {html.escape(details['description'])}
        </div>

        <div style="
            margin-top:20px;
            padding-top:15px;
            border-top:1px solid #55515A;
            color:#F3AD98;
            font-size:12px;
        ">
            ✓ Analysis completed successfully
        </div>

    </div>
    """)

    st.caption(
        "This is the predicted category, not a probability "
        "or confidence score."
    )


# =====================================================
# 11. CATEGORY EXPLORER
# =====================================================

st.html("""
<div style="padding:35px 0 15px;">

    <div class="eyebrow">03 — EXPLORE THE DATASET</div>

    <div class="section-heading">
        Six worlds of ideas.
    </div>

    <div class="section-description">
        The model classifies speeches into six different
        subject categories.
    </div>

</div>
""")

category_columns = st.columns(3)

for index, (name, details) in enumerate(categories.items()):

    with category_columns[index % 3]:

        st.html(f"""
        <div class="category-card">

            <div class="category-icon">
                {details['emoji']}
            </div>

            <div class="category-title">
                {html.escape(name)}
            </div>

            <div class="category-description">
                {html.escape(details['description'])}
            </div>

        </div>
        """)


# =====================================================
# 12. PREDICTION HISTORY
# =====================================================

st.html("""
<div style="padding:35px 0 15px;">

    <div class="eyebrow">04 — RECENT ACTIVITY</div>

    <div class="section-heading">
        Your analysis history.
    </div>

    <div class="section-description">
        Review your recently classified speeches.
    </div>

</div>
""")

history = st.session_state.prediction_history

if history:

    st.html(f"""
    <div class="stat-card">
        <div class="stat-number">{len(history)}</div>
        <div class="stat-label">Recent predictions in this session</div>
    </div>
    """)

    for index, item in enumerate(history, start=1):

        category = item["category"]
        emoji = categories[category]["emoji"]

        safe_speech = html.escape(item["speech"])

        preview = (
            safe_speech[:220] + "..."
            if len(safe_speech) > 220
            else safe_speech
        )

        st.html(f"""
        <div class="history-card">

            <div class="history-category">
                {index:02d} &nbsp; {emoji} {html.escape(category)}
            </div>

            <div class="history-text">
                {preview}
            </div>

            <div style="
                color:#A09AA2;
                font-size:11px;
                margin-top:10px;
            ">
                {item['words']} words
            </div>

        </div>
        """)

    st.button(
        "Clear Prediction History",
        on_click=clear_history
    )

else:

    st.info(
        "No predictions yet. Analyze your first speech "
        "to start building your history."
    )


# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.html("""
<div class="footer">

    <div style="
        font-family:'Playfair Display',serif;
        font-size:20px;
        color:#39353D;
        margin-bottom:8px;
    ">
        TED Speech Studio
    </div>

    An NLP and Machine Learning Project

    <br><br>

    Built with Python · Scikit-learn · Streamlit

    <br><br>

    © 2026 TED Speech Classification

</div>
""")
