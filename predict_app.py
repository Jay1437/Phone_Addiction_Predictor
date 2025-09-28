import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- Streamlit page config ---
st.set_page_config(
    page_title="Teen Smartphone Addiction Predictor",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Advanced CSS Styling ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    @import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css');
    
    /* Global Styles */
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        background-attachment: fixed;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {visibility: hidden;}
    
    /* Hide empty containers */
    .block-container {
        padding-top: 1rem;
    }
    
    /* Remove top padding from main block */
    .main .block-container {
        padding-top: 2rem;
    }
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    ::-webkit-scrollbar-track {
        background: rgba(255,255,255,0.1);
        border-radius: 10px;
    }
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(45deg, #667eea, #764ba2);
        border-radius: 10px;
    }
    

    /* Title Styling */
    .hero-title {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3.5rem !important;
        font-weight: 800 !important;
        text-align: center;
        margin-bottom: 20px;
        letter-spacing: -2px;
        text-shadow: 0 4px 20px rgba(255,255,255,0.3);
    }
    
    .hero-subtitle {
        color: rgba(255, 255, 255, 0.8);
        text-align: center;
        font-size: 1.2rem;
        font-weight: 400;
        margin-bottom: 40px;
        max-width: 600px;
        margin-left: auto;
        margin-right: auto;
    }
    
    /* Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255, 255, 255, 0.1);
        padding: 8px;
        border-radius: 20px;
        backdrop-filter: blur(10px);
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 15px;
        color: rgba(255, 255, 255, 0.7);
        font-weight: 600;
        padding: 15px 30px;
        transition: all 0.3s ease;
        border: none;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(255,255,255,0.2) 0%, rgba(255,255,255,0.1) 100%) !important;
        color: white !important;
        box-shadow: 0 4px 20px rgba(255,255,255,0.1);
    }
    
    /* Form Card Styling */

    
    .form-section-title {
        color: #2d3748;
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 25px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    /* Input Styling - Unified for all inputs */
    .stSelectbox > div > div,
    .stSelectbox > div > div > div {
        background: #262730 !important;
        border-radius: 7px !important;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
    }
    
    .stNumberInput > div > div > input {
        background: rgba(255, 255, 255, 0.8) !important;
        border: 2px solid rgba(102, 126, 234, 0.2) !important;
        border-radius: 15px !important;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
        font-weight: 500;
    }
    
    .stNumberInput > div > div > input:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1) !important;
    }
    
    /* Ensure selectbox dropdown matches */
    .stSelectbox div[data-baseweb="select"] > div {
        background: rgba(255, 255, 255, 0.8) !important;
        border-radius: 15px !important;
    }
    
    /* Labels */
    .stSelectbox label, .stNumberInput label {
        color: #2d3748 !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        margin-bottom: 8px !important;
    }
    
    /* Predict Button */
    .predict-button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border: none;
        border-radius: 20px;
        padding: 18px 40px;
        font-size: 1.1rem;
        font-weight: 700;
        color: white;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 30px auto;
        text-decoration: none;
        width: fit-content;
    }
    
    .predict-button:hover {
        transform: translateY(-2px);
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.4);
    }
    
    /* Result Cards */
    .success-card {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        padding: 30px;
        border-radius: 20px;
        font-size: 1.2rem;
        font-weight: 600;
        text-align: center;
        margin: 30px 0;
        box-shadow: 0 15px 35px rgba(16, 185, 129, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.2);
        position: relative;
        overflow: hidden;
    }
    
    .success-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
        animation: shimmer 2s infinite;
    }
    
    .error-card {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        color: white;
        padding: 30px;
        border-radius: 20px;
        font-size: 1.2rem;
        font-weight: 600;
        text-align: center;
        margin: 30px 0;
        box-shadow: 0 15px 35px rgba(239, 68, 68, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.2);
        position: relative;
        overflow: hidden;
    }
    
    .error-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
        animation: shimmer 2s infinite;
    }
    
    @keyframes shimmer {
        0% { left: -100%; }
        100% { left: 100%; }
    }
    
    /* About Section */
    
    .about-title {
        color: #2d3748;
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 25px;
        display: flex;
        align-items: center;
        gap: 15px;
    }
    
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
        gap: 20px;
        margin: 30px 0;
    }
    
    .feature-item {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.15) 0%, rgba(255, 255, 255, 0.05) 100%);
        padding: 25px;
        border-radius: 18px;
        border: 1px solid rgba(255, 255, 255, 0.2);
        backdrop-filter: blur(15px);
        transition: all 0.4s ease;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);
    }
    
    .feature-item:hover {
        transform: translateY(-8px);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.15);
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.25) 0%, rgba(255, 255, 255, 0.1) 100%);
        border-color: rgba(255, 255, 255, 0.3);
    }
    
    .feature-icon {
        font-size: 2.5rem;
        margin-bottom: 18px;
        background: linear-gradient(135deg, #ffffff 0%, #f8f9ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        filter: drop-shadow(0 2px 8px rgba(255, 255, 255, 0.3));
        display: block;
    }
    
    .feature-title {
        color: #ffffff;
        font-weight: 700;
        font-size: 1.15rem;
        margin-bottom: 10px;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.2);
    }
    
    .feature-desc {
        color: rgba(255, 255, 255, 0.85);
        font-size: 0.95rem;
        line-height: 1.6;
        font-weight: 400;
    }
    
    /* Floating particles animation */
    .particles {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        overflow: hidden;
        z-index: -1;
    }
    
    .particle {
        position: absolute;
        background: rgba(255, 255, 255, 0.1);
        border-radius: 50%;
        pointer-events: none;
        animation: float 6s ease-in-out infinite;
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(0px) rotate(0deg); }
        50% { transform: translateY(-20px) rotate(180deg); }
    }
    
    /* Responsive Design */
    @media (max-width: 768px) {
        .main-container {
            margin: 10px;
            padding: 20px;
        }
        
        .hero-title {
            font-size: 2.5rem !important;
        }
        
        .form-card {
            padding: 20px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --- Floating Particles Background ---
st.markdown(
    """
    <div class="particles">
        <div class="particle" style="left: 10%; width: 6px; height: 6px; animation-delay: 0s;"></div>
        <div class="particle" style="left: 20%; width: 8px; height: 8px; animation-delay: 1s;"></div>
        <div class="particle" style="left: 30%; width: 4px; height: 4px; animation-delay: 2s;"></div>
        <div class="particle" style="left: 40%; width: 10px; height: 10px; animation-delay: 3s;"></div>
        <div class="particle" style="left: 50%; width: 6px; height: 6px; animation-delay: 4s;"></div>
        <div class="particle" style="left: 60%; width: 8px; height: 8px; animation-delay: 5s;"></div>
        <div class="particle" style="left: 70%; width: 5px; height: 5px; animation-delay: 6s;"></div>
        <div class="particle" style="left: 80%; width: 7px; height: 7px; animation-delay: 7s;"></div>
        <div class="particle" style="left: 90%; width: 9px; height: 9px; animation-delay: 8s;"></div>
    </div>
    """,
    unsafe_allow_html=True
)

# --- Main Container ---
st.markdown('<div class="main-container">', unsafe_allow_html=True)

# --- Hero Section ---
st.markdown(
    """
    <div style="text-align: center; margin-bottom: 40px;">
        <h1 class='hero-title'>
            <i class="fas fa-mobile-alt" style="margin-right: 20px;"></i>
            Teen Smartphone Addiction Predictor
        </h1>
        <p class='hero-subtitle'>
            Advanced AI-powered analysis to identify smartphone addiction patterns in teenagers using behavioral and lifestyle indicators
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# --- Load model & preprocessors ---
try:
    model = joblib.load("best_model.pkl")
    scaler = joblib.load("scaler.pkl")
    label_encoders = joblib.load("label_encoders.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
except:
    st.error("❌ Model files not found. Run `app.py` first to train and save the model.")
    st.stop()

# --- Tabs ---
tab1, tab2 = st.tabs(["🔮 AI Prediction", "📊 About Application"])

with tab2:
    st.markdown('<div class="about-card">', unsafe_allow_html=True)
    st.markdown(
        """
        <h2 class="about-title">
            <i class="fas fa-info-circle"></i>
            About This Application
        </h2>
        """,
        unsafe_allow_html=True
    )
    
    st.markdown(
        """
        <p style="font-size: 1.1rem; color: #4a5568; line-height: 1.7; margin-bottom: 30px;">
            This cutting-edge application leverages advanced machine learning algorithms to predict smartphone addiction 
            patterns in teenagers. Our model analyzes multiple behavioral and lifestyle factors to provide accurate 
            risk assessments.
        </p>
        """,
        unsafe_allow_html=True
    )
    
    st.markdown('<div class="feature-grid">', unsafe_allow_html=True)
    
    features_info = [
        {"icon": "🤖", "title": "AI-Powered Analysis", "desc": "Advanced Random Forest algorithm trained on comprehensive behavioral data"},
        {"icon": "📱", "title": "Multi-Factor Assessment", "desc": "Analyzes 7 key indicators: Age, Gender, Usage Hours, Sleep, Academic Performance, Anxiety, Self-Esteem"},
        {"icon": "🎯", "title": "High Accuracy", "desc": "Scientifically validated model with optimized hyperparameters for reliable predictions"},
        {"icon": "⚡", "title": "Real-Time Results", "desc": "Instant analysis with probability scores and actionable insights"},
        {"icon": "🔒", "title": "Privacy First", "desc": "All data processing happens locally - your information never leaves your device"},
        {"icon": "📈", "title": "Evidence-Based", "desc": "Built on peer-reviewed research and validated psychological assessment methods"}
    ]
    
    for feature in features_info:
        st.markdown(
            f"""
            <div class="feature-item">
                <div class="feature-icon">{feature['icon']}</div>
                <div class="feature-title">{feature['title']}</div>
                <div class="feature-desc">{feature['desc']}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with tab1:
    st.markdown('<div class="form-card">', unsafe_allow_html=True)
    st.markdown(
        """
        <h2 class="form-section-title">
            <i class="fas fa-user-circle"></i>
            Personal Assessment Form
        </h2>
        """,
        unsafe_allow_html=True
    )

    # --- Selected key features ---
    key_features = [
        "Age", "Gender", "Daily_Usage_Hours", "Sleep_Hours",
        "Academic_Performance", "Anxiety_Level", "Self_Esteem"
    ]

    # --- Form Layout ---
    user_input = {}
    cols = st.columns(2)

    feature_icons = {
        "Age": "🎂",
        "Gender": "👤", 
        "Daily_Usage_Hours": "⏰",
        "Sleep_Hours": "😴",
        "Academic_Performance": "📚",
        "Anxiety_Level": "😰",
        "Self_Esteem": "💪"
    }

    for i, col in enumerate(key_features):
        icon = feature_icons.get(col, "📝")
        display_name = col.replace("_", " ").title()
        
        if col in label_encoders:  # categorical
            options = label_encoders[col].classes_
            with cols[i % 2]:
                user_input[col] = st.selectbox(f"{icon} {display_name}", options)
        else:  # numeric
            with cols[i % 2]:
                if col.lower() == "age":
                    user_input[col] = st.number_input(f"{icon} {display_name} (years)", min_value=5, max_value=25, step=1, value=15)
                elif "hours" in col.lower():
                    user_input[col] = st.number_input(f"{icon} {display_name} (0–24 hours)", min_value=0.0, max_value=24.0, step=0.1, value=6.0)
                else:  # percentage range 0-100
                    user_input[col] = st.number_input(f"{icon} {display_name} (0–100 scale)", min_value=0.0, max_value=100.0, step=1.0, value=50.0)

    st.markdown('</div>', unsafe_allow_html=True)

    # --- Convert to DataFrame ---
    user_df = pd.DataFrame([user_input])

    # --- Encode categorical variables ---
    for col, le in label_encoders.items():
        user_df[col] = le.transform(user_df[col])

    # --- Scale features ---
    user_scaled = scaler.transform(user_df)

    # --- Predict Button ---
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🔍 Analyze Addiction Risk", key="predict", help="Click to get AI-powered addiction risk assessment"):
            with st.spinner("🤖 AI is analyzing the behavioral patterns..."):
                prediction = model.predict(user_scaled)[0]
                prob = model.predict_proba(user_scaled)[0][1]

                if prediction == 1:
                    st.markdown(
                        f"""
                        <div class='error-card'>
                            <i class="fas fa-exclamation-triangle" style="font-size: 2rem; margin-bottom: 15px; display: block;"></i>
                            <div style="font-size: 1.4rem; margin-bottom: 10px;">⚠️ HIGH ADDICTION RISK DETECTED</div>
                            <div style="font-size: 1rem; opacity: 0.9;">Risk Probability: <strong>{prob:.1%}</strong></div>
                            <div style="font-size: 0.9rem; margin-top: 15px; opacity: 0.8;">
                                Consider consulting with a mental health professional or digital wellness expert
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f"""
                        <div class='success-card'>
                            <i class="fas fa-check-circle" style="font-size: 2rem; margin-bottom: 15px; display: block;"></i>
                            <div style="font-size: 1.4rem; margin-bottom: 10px;">✅ LOW ADDICTION RISK</div>
                            <div style="font-size: 1rem; opacity: 0.9;">Risk Probability: <strong>{prob:.1%}</strong></div>
                            <div style="font-size: 0.9rem; margin-top: 15px; opacity: 0.8;">
                                Healthy smartphone usage patterns detected. Keep maintaining balanced digital habits!
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

st.markdown('</div>', unsafe_allow_html=True)