# ============================================================
# 🏋️ FITBIT PROJECT — Streamlit Web App
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# ── Page Config ──
st.set_page_config(
    page_title="Fitbit ML Project",
    page_icon="🏋️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1F5C99;
        text-align: center;
        padding: 10px;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #555;
        text-align: center;
        margin-bottom: 20px;
    }
    .metric-card {
        background: linear-gradient(135deg, #1F5C99, #2E75B6);
        color: white;
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        margin: 5px;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
    }
    .metric-label {
        font-size: 0.85rem;
        opacity: 0.85;
    }
    .success-box {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border-left: 5px solid #17a2b8;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .stButton > button {
        background: linear-gradient(135deg, #1F5C99, #2E75B6);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 30px;
        font-size: 1rem;
        font-weight: bold;
        width: 100%;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #174a7c, #1F5C99);
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# DATA LOADING & PREPROCESSING (Cached)
# ============================================================
@st.cache_data
def load_data():
    df = pd.read_csv('Fitbit_dataset.csv')
    df = df.drop(columns=['Unnamed: 0'], errors='ignore')
    return df

@st.cache_resource
def train_models(df):
    df_model = df.copy()
    le = LabelEncoder()
    df_model['Gender'] = le.fit_transform(df_model['Gender'])
    df_model['Workout_Type'] = le.fit_transform(df_model['Workout_Type'])

    def cap_outliers(df, col):
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        df[col] = df[col].clip(Q1 - 1.5*IQR, Q3 + 1.5*IQR)
        return df

    for col in ['Max_BPM','Avg_BPM','Session_Duration (hours)','Calories_Burned (kcal)']:
        df_model = cap_outliers(df_model, col)

    target = 'Calories_Burned (kcal)'
    X = df_model.drop(columns=[target])
    y = df_model[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    models = {
        'Linear Regression' : LinearRegression(),
        'Ridge Regression'  : Ridge(alpha=1.0),
        'Lasso Regression'  : Lasso(alpha=1.0),
        'KNN Regressor'     : KNeighborsRegressor(n_neighbors=5),
        'Decision Tree'     : DecisionTreeRegressor(random_state=42),
        'Random Forest'     : RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost'           : XGBRegressor(n_estimators=100, random_state=42, verbosity=0),
        'SVR'               : SVR(kernel='rbf')
    }

    results = []
    trained = {}
    for name, model in models.items():
        model.fit(X_train_sc, y_train)
        y_pred = model.predict(X_test_sc)
        results.append({
            'Model': name,
            'MAE'  : round(mean_absolute_error(y_test, y_pred), 2),
            'RMSE' : round(np.sqrt(mean_squared_error(y_test, y_pred)), 2),
            'R2'   : round(r2_score(y_test, y_pred), 4)
        })
        trained[name] = model

    results_df = pd.DataFrame(results).sort_values('R2', ascending=False).reset_index(drop=True)
    return trained, results_df, scaler, X.columns.tolist(), X_test_sc, y_test, df_model

@st.cache_resource
def run_clustering(df):
    df_c = df.copy()
    le = LabelEncoder()
    df_c['Gender'] = le.fit_transform(df_c['Gender'])
    df_c['Workout_Type'] = le.fit_transform(df_c['Workout_Type'])
    df_c = df_c.drop(columns=['Calories_Burned (kcal)', 'Workout_Type'], errors='ignore')
    scaler_c = StandardScaler()
    X_sc = scaler_c.fit_transform(df_c)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_sc)

    sil_scores = []
    K_range = range(2, 10)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_pca)
        sil_scores.append(silhouette_score(X_pca, labels))

    best_k = list(K_range)[sil_scores.index(max(sil_scores))]
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_pca)
    final_sil = silhouette_score(X_pca, labels)

    return X_pca, labels, best_k, final_sil, list(K_range), sil_scores, pca

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.markdown("## 🏋️ Fitbit ML Project")
st.sidebar.markdown("---")
page = st.sidebar.radio("📌 Navigation", [
    "🏠 Home",
    "📊 EDA & Dataset",
    "🤖 Calorie Predictor",
    "📈 Model Comparison",
    "🔵 Workout Clustering"
])
st.sidebar.markdown("---")
st.sidebar.markdown("**🎯 Project Goals**")
st.sidebar.success("✅ R² ≥ 0.80 — Achieved 0.9982")
st.sidebar.success("✅ Silhouette ≥ 0.15 — Achieved 0.4075")
st.sidebar.markdown("---")
st.sidebar.markdown("**📁 Dataset**")
st.sidebar.info("14,102 rows × 18 columns")

# Load data
try:
    df = load_data()
    data_loaded = True
except:
    data_loaded = False

# ============================================================
# PAGE 1: HOME
# ============================================================
if page == "🏠 Home":
    st.markdown('<div class="main-title">🏋️ Fitbit ML Project</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Calorie Burn Prediction & Workout Pattern Clustering</div>', unsafe_allow_html=True)
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown('<div class="metric-card"><div class="metric-value">14,102</div><div class="metric-label">Total Records</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card"><div class="metric-value">8</div><div class="metric-label">ML Models Trained</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card"><div class="metric-value">0.9982</div><div class="metric-label">Best R² Score</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown('<div class="metric-card"><div class="metric-value">0.4075</div><div class="metric-label">Silhouette Score</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🎯 Problem Statement")
        st.markdown("""
        Accurate calorie estimation during workouts is critical for modern fitness tracking.
        This project builds a machine learning system that:

        - **Predicts** calories burned per workout session
        - **Clusters** users by workout behavior patterns
        - **Analyzes** key features influencing calorie burn
        """)

        st.markdown("### 🛠️ Tech Stack")
        tech_df = pd.DataFrame({
            'Tool': ['Python', 'Pandas/NumPy', 'Scikit-learn', 'XGBoost', 'Streamlit', 'Matplotlib/Seaborn'],
            'Purpose': ['Programming', 'Data Processing', 'ML Models', 'Gradient Boosting', 'Web App', 'Visualization']
        })
        st.dataframe(tech_df, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("### 📋 Project Tasks")
        st.markdown("""
        #### Task 1 — Supervised Learning (Regression)
        - Linear, Ridge, Lasso Regression
        - KNN, Decision Tree, Random Forest
        - XGBoost, SVR
        - **Target: R² ≥ 0.80**
        """)
        st.success("✅ Best Model: Random Forest — R² = 0.9982")

        st.markdown("""
        #### Task 2 — Unsupervised Learning (Clustering)
        - PCA for dimensionality reduction
        - KMeans Clustering
        - Silhouette Score evaluation
        - **Target: Silhouette ≥ 0.15**
        """)
        st.success("✅ Best K=7 Clusters — Silhouette = 0.4075")

    st.markdown("---")
    st.markdown("### 💼 Business Use Cases")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("📱 **Wearable Apps**\nReal-time calorie burn prediction during workouts")
    with col2:
        st.info("🎯 **Fitness Coaching**\nPersonalized workout intensity recommendations")
    with col3:
        st.info("👥 **User Segmentation**\nIdentify workout behavior patterns")

# ============================================================
# PAGE 2: EDA
# ============================================================
elif page == "📊 EDA & Dataset":
    st.markdown("## 📊 Exploratory Data Analysis")

    if not data_loaded:
        st.error("❌ Fitbit_dataset.csv not found! Please check the file path.")
        st.stop()

    tab1, tab2, tab3 = st.tabs(["📋 Dataset Overview", "📈 Distributions", "🔥 Correlations"])

    with tab1:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Rows", f"{df.shape[0]:,}")
        col2.metric("Total Columns", df.shape[1])
        col3.metric("Missing Values", df.isnull().sum().sum())

        st.markdown("#### 👀 Sample Data (First 10 rows)")
        st.dataframe(df.head(10), use_container_width=True)

        st.markdown("#### 📊 Statistical Summary")
        st.dataframe(df.describe().round(2), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### 🏃 Workout Types")
            wt_counts = df['Workout_Type'].value_counts().reset_index()
            wt_counts.columns = ['Workout Type', 'Count']
            st.dataframe(wt_counts, use_container_width=True, hide_index=True)
        with col2:
            st.markdown("#### 👥 Gender Distribution")
            g_counts = df['Gender'].value_counts().reset_index()
            g_counts.columns = ['Gender', 'Count']
            st.dataframe(g_counts, use_container_width=True, hide_index=True)

    with tab2:
        col1, col2 = st.columns(2)

        with col1:
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.histplot(df['Calories_Burned (kcal)'], kde=True, color='coral', ax=ax)
            ax.set_title('Calories Burned Distribution', fontweight='bold')
            ax.set_xlabel('Calories (kcal)')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        with col2:
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.boxplot(x='Workout_Type', y='Calories_Burned (kcal)', data=df, palette='Set2', ax=ax)
            ax.set_title('Workout Type vs Calories', fontweight='bold')
            ax.tick_params(axis='x', rotation=30)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.scatterplot(x='Session_Duration (hours)', y='Calories_Burned (kcal)',
                          data=df, alpha=0.4, color='teal', ax=ax)
            ax.set_title('Session Duration vs Calories', fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        with col2:
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.scatterplot(x='Avg_BPM', y='Calories_Burned (kcal)',
                          hue='Gender', data=df, alpha=0.4, palette='Set1', ax=ax)
            ax.set_title('Heart Rate vs Calories by Gender', fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    with tab3:
        fig, ax = plt.subplots(figsize=(12, 8))
        numeric_df = df.select_dtypes(include=[np.number])
        sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='coolwarm',
                   linewidths=0.5, ax=ax)
        ax.set_title('Feature Correlation Heatmap', fontweight='bold', fontsize=14)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        st.info("💡 Values close to 1.0 or -1.0 = Strong relationship with Calories Burned")

# ============================================================
# PAGE 3: CALORIE PREDICTOR
# ============================================================
elif page == "🤖 Calorie Predictor":
    st.markdown("## 🤖 Calorie Burn Predictor")
    st.markdown("உங்க workout details enter பண்ணுங்க — AI predict பண்ணும்! 🔮")

    if not data_loaded:
        st.error("❌ Dataset not found!")
        st.stop()

    with st.spinner("🔄 Models training... கொஞ்சம் wait பண்ணுங்க..."):
        trained, results_df, scaler, feature_cols, X_test_sc, y_test, df_model = train_models(df)

    st.success("✅ Models ready!")

    best_model_name = results_df.iloc[0]['Model']
    st.markdown(f"**Using Best Model: {best_model_name} (R² = {results_df.iloc[0]['R2']})**")

    st.markdown("---")
    st.markdown("### 📝 Enter Your Workout Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**👤 Personal Info**")
        age = st.slider("Age", 18, 60, 30)
        gender = st.selectbox("Gender", ["Male", "Female"])
        weight = st.slider("Weight (kg)", 40, 130, 70)
        height = st.slider("Height (m)", 1.45, 1.95, 1.70, step=0.01)
        experience = st.selectbox("Experience Level", [0, 1, 2, 3],
                                  format_func=lambda x: {0:"Beginner",1:"Intermediate",2:"Advanced",3:"Expert"}[x])

    with col2:
        st.markdown("**💓 Heart Rate**")
        max_bpm = st.slider("Max BPM", 150, 210, 185)
        avg_bpm = st.slider("Avg BPM", 100, 190, 148)
        resting_bpm = st.slider("Resting BPM", 50, 90, 70)
        fat_pct = st.slider("Fat Percentage (%)", 5, 45, 22)

    with col3:
        st.markdown("**🏃 Workout Details**")
        workout_type = st.selectbox("Workout Type", ["Cardio", "HIIT", "Mixed", "Strength", "Yoga"])
        session_dur = st.slider("Session Duration (hours)", 0.25, 2.0, 0.8, step=0.05)
        water_intake = st.slider("Water Intake (liters)", 1.5, 6.0, 3.5, step=0.1)
        freq = st.slider("Workout Frequency (days/week)", 1, 7, 4)

    # Derived features
    bmi = weight / (height ** 2)
    wt_encode = {"Cardio":0,"HIIT":1,"Mixed":2,"Strength":3,"Yoga":4}
    gender_encode = 1 if gender == "Male" else 0

    # Base MET lookup
    base_met_map = {"Cardio": 7.0, "HIIT": 8.0, "Mixed": 7.0, "Strength": 6.0, "Yoga": 3.0}
    base_met = base_met_map[workout_type]
    hr_intensity = avg_bpm / max_bpm
    effective_met = base_met * hr_intensity

    input_data = pd.DataFrame([[
        age, gender_encode, weight, height, max_bpm, avg_bpm, resting_bpm,
        session_dur, wt_encode[workout_type], fat_pct, water_intake, freq,
        experience, bmi, base_met, hr_intensity, effective_met
    ]], columns=feature_cols)

    st.markdown("---")
    if st.button("🔮 Predict Calories Burned!"):
        input_scaled = scaler.transform(input_data)
        best_model = trained[best_model_name]
        prediction = best_model.predict(input_scaled)[0]

        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{prediction:.0f} kcal</div><div class="metric-label">Predicted Calories Burned</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{bmi:.1f}</div><div class="metric-label">Your BMI</div></div>', unsafe_allow_html=True)
        with col3:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{hr_intensity:.2f}</div><div class="metric-label">HR Intensity</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        if prediction < 150:
            st.info(f"🧘 Low Intensity Workout — {prediction:.0f} kcal burned. Consider increasing duration!")
        elif prediction < 300:
            st.success(f"🏃 Moderate Workout — {prediction:.0f} kcal burned. Good job!")
        elif prediction < 500:
            st.success(f"💪 High Intensity — {prediction:.0f} kcal burned. Excellent!")
        else:
            st.success(f"🔥 Elite Performance — {prediction:.0f} kcal burned. Outstanding! 🏆")

        st.markdown(f"**Model Used:** {best_model_name} | **BMI:** {bmi:.1f} | **HR Intensity:** {hr_intensity:.2f}")

# ============================================================
# PAGE 4: MODEL COMPARISON
# ============================================================
elif page == "📈 Model Comparison":
    st.markdown("## 📈 Model Performance Comparison")

    if not data_loaded:
        st.error("❌ Dataset not found!")
        st.stop()

    with st.spinner("🔄 Training all 8 models..."):
        trained, results_df, scaler, feature_cols, X_test_sc, y_test, df_model = train_models(df)

    st.success(f"✅ Best Model: **{results_df.iloc[0]['Model']}** — R² = **{results_df.iloc[0]['R2']}**")

    # Results Table
    st.markdown("### 📊 Results Table")
    display_df = results_df.copy()
    display_df.index = display_df.index + 1
    display_df['Status'] = display_df['R2'].apply(lambda x: '✅ PASS' if x >= 0.80 else '❌ FAIL')
    st.dataframe(display_df.rename(columns={'R2':'R² Score'}), use_container_width=True)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ['#1F5C99' if i == 0 else '#7FB3D3' for i in range(len(results_df))]
        bars = ax.barh(results_df['Model'], results_df['R2'], color=colors)
        ax.axvline(x=0.80, color='red', linestyle='--', linewidth=2, label='Target: 0.80')
        ax.set_title('R² Score Comparison\n(அதிகம் = நல்லது ↑)', fontweight='bold')
        ax.set_xlabel('R² Score')
        ax.legend()
        for bar, val in zip(bars, results_df['R2']):
            ax.text(val - 0.02, bar.get_y() + bar.get_height()/2,
                   f'{val:.4f}', va='center', ha='right', color='white', fontsize=8, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(8, 5))
        colors2 = ['#28a745' if i == 0 else '#90EE90' for i in range(len(results_df))]
        ax.barh(results_df['Model'], results_df['MAE'], color=colors2)
        ax.set_title('MAE Comparison\n(குறைவு = நல்லது ↓)', fontweight='bold')
        ax.set_xlabel('Mean Absolute Error')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Actual vs Predicted
    st.markdown("### 🎯 Best Model: Actual vs Predicted")
    best_model = trained[results_df.iloc[0]['Model']]
    y_pred_best = best_model.predict(X_test_sc)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_pred_best, alpha=0.4, color='steelblue',
               edgecolors='white', linewidth=0.3, s=20)
    mn, mx = y_test.min(), y_test.max()
    ax.plot([mn, mx], [mn, mx], 'r--', lw=2, label='Perfect Prediction')
    ax.set_xlabel('Actual Calories (kcal)')
    ax.set_ylabel('Predicted Calories (kcal)')
    ax.set_title(f'Best Model: {results_df.iloc[0]["Model"]}\nActual vs Predicted', fontweight='bold')
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Feature Importance
    st.markdown("### 🌟 Feature Importance (Random Forest)")
    rf_model = trained['Random Forest']
    feature_names = df.drop(columns=['Calories_Burned (kcal)']).columns
    le = LabelEncoder()
    df_temp = df.copy()
    df_temp['Gender'] = le.fit_transform(df_temp['Gender'])
    df_temp['Workout_Type'] = le.fit_transform(df_temp['Workout_Type'])
    X_temp = df_temp.drop(columns=['Calories_Burned (kcal)'])

    importances = pd.Series(rf_model.feature_importances_, index=X_temp.columns).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    colors_imp = ['#1F5C99' if v > importances.quantile(0.75) else '#7FB3D3' for v in importances]
    importances.plot(kind='barh', ax=ax, color=colors_imp)
    ax.set_title('Feature Importance — Random Forest\n(எந்த feature அதிக முக்கியம்?)', fontweight='bold')
    ax.set_xlabel('Importance Score')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ============================================================
# PAGE 5: CLUSTERING
# ============================================================
elif page == "🔵 Workout Clustering":
    st.markdown("## 🔵 Workout Pattern Clustering")
    st.markdown("Labels இல்லாம hidden workout patterns கண்டுபிடிக்கிறோம்!")

    if not data_loaded:
        st.error("❌ Dataset not found!")
        st.stop()

    with st.spinner("🔄 Running PCA + KMeans..."):
        X_pca, labels, best_k, final_sil, K_range, sil_scores, pca = run_clustering(df)

    col1, col2, col3 = st.columns(3)
    col1.metric("Best K (Clusters)", best_k)
    col2.metric("Silhouette Score", f"{final_sil:.4f}")
    col3.metric("Target Achieved", "✅ Yes" if final_sil >= 0.15 else "❌ No")

    if final_sil >= 0.15:
        st.success(f"✅ Silhouette Score {final_sil:.4f} ≥ 0.15 — TARGET ACHIEVED! 🎉")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        # Elbow Method
        fig, ax = plt.subplots(figsize=(7, 4))
        inertias = []
        for k in K_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(X_pca)
            inertias.append(km.inertia_)
        ax.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
        ax.set_title('Elbow Method\n(Bend ஆகும் இடம் = Best K)', fontweight='bold')
        ax.set_xlabel('Number of Clusters (K)')
        ax.set_ylabel('Inertia')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        # Silhouette Scores
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(K_range, sil_scores, 'rs-', linewidth=2, markersize=8)
        ax.axhline(y=0.15, color='green', linestyle='--', linewidth=2, label='Min: 0.15')
        ax.axvline(x=best_k, color='blue', linestyle=':', linewidth=2, label=f'Best K={best_k}')
        ax.set_title('Silhouette Score\n(அதிகம் = நல்ல clusters)', fontweight='bold')
        ax.set_xlabel('K'); ax.set_ylabel('Silhouette Score')
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Cluster Visualization
    st.markdown("### 🎨 Cluster Visualization (PCA Space)")
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels,
                        cmap='tab10', alpha=0.6, edgecolors='white',
                        linewidth=0.3, s=30)
    plt.colorbar(scatter, ax=ax, label='Cluster')
    ax.set_title(f'KMeans Clustering — {best_k} Workout Pattern Clusters\n(PCA 2D View)', fontweight='bold')
    ax.set_xlabel(f'PCA Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
    ax.set_ylabel(f'PCA Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Cluster Profiles
    st.markdown("### 📋 Cluster Profiles")
    df_analysis = df.copy()
    df_analysis['Cluster'] = labels
    profile = df_analysis.groupby('Cluster')[
        ['Age','Weight (kg)','Session_Duration (hours)',
         'Avg_BPM','Fat_Percentage','Calories_Burned (kcal)']
    ].mean().round(2)
    profile.index = [f"Cluster {i}" for i in profile.index]
    st.dataframe(profile, use_container_width=True)

    # Cluster Bar Charts
    col1, col2, col3 = st.columns(3)
    cp = df_analysis.groupby('Cluster')[
        ['Session_Duration (hours)', 'Avg_BPM', 'Calories_Burned (kcal)']
    ].mean()

    with col1:
        fig, ax = plt.subplots(figsize=(5, 4))
        cp['Session_Duration (hours)'].plot(kind='bar', ax=ax, color='steelblue', edgecolor='white')
        ax.set_title('Avg Session Duration', fontweight='bold')
        ax.set_xlabel('Cluster'); ax.tick_params(axis='x', rotation=0)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(5, 4))
        cp['Avg_BPM'].plot(kind='bar', ax=ax, color='salmon', edgecolor='white')
        ax.set_title('Avg Heart Rate (BPM)', fontweight='bold')
        ax.set_xlabel('Cluster'); ax.tick_params(axis='x', rotation=0)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col3:
        fig, ax = plt.subplots(figsize=(5, 4))
        cp['Calories_Burned (kcal)'].plot(kind='bar', ax=ax, color='mediumseagreen', edgecolor='white')
        ax.set_title('Avg Calories Burned', fontweight='bold')
        ax.set_xlabel('Cluster'); ax.tick_params(axis='x', rotation=0)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")
    st.markdown("### 💡 Cluster Insights")
    st.info("""
    **7 Workout Behavior Clusters identified:**
    - 🧘 **Low-intensity clusters** → Beginners / Yoga users
    - 🏃 **Medium-intensity clusters** → Regular gym-goers
    - 💪 **High-intensity clusters** → HIIT / Advanced athletes
    - 🏆 **Elite clusters** → Maximum calorie burners

    These clusters can be used for **personalized fitness recommendations**!
    """)
