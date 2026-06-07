# ============================================================
# 🏋️ FITBIT PROJECT — Calorie Burn Prediction & Clustering
# ============================================================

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

print("=" * 60)
print("🏋️  FITBIT ML PROJECT STARTING...")
print("=" * 60)

# ============================================================
# STEP 1: DATA LOADING
# ============================================================
print("\n📂 STEP 1: Data Loading...")

df = pd.read_csv('Fitbit_dataset.csv')
df = df.drop(columns=['Unnamed: 0'], errors='ignore')

print(f"✅ Data loaded! Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print(f"Columns: {df.columns.tolist()}")

# ============================================================
# STEP 2: EDA — EXPLORATORY DATA ANALYSIS
# ============================================================
print("\n🔍 STEP 2: EDA...")

print("\nBasic Stats (Calories_Burned):")
print(df['Calories_Burned (kcal)'].describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nWorkout Types:", df['Workout_Type'].unique())
print("Gender Values:", df['Gender'].unique())

# ── EDA GRAPHS ──
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('EDA — Fitbit Dataset Analysis', fontsize=14, fontweight='bold')

# Graph 1: Calories Distribution
sns.histplot(df['Calories_Burned (kcal)'], kde=True, color='coral', ax=axes[0,0])
axes[0,0].set_title('Calories Burned Distribution')

# Graph 2: Workout Type vs Calories
sns.boxplot(x='Workout_Type', y='Calories_Burned (kcal)', data=df,
            palette='Set2', ax=axes[0,1])
axes[0,1].set_title('Workout Type vs Calories')
axes[0,1].tick_params(axis='x', rotation=30)

# Graph 3: Age vs Calories
sns.scatterplot(x='Age', y='Calories_Burned (kcal)', hue='Gender',
                data=df, alpha=0.4, palette='Set1', ax=axes[0,2])
axes[0,2].set_title('Age vs Calories by Gender')

# Graph 4: Session Duration vs Calories
sns.scatterplot(x='Session_Duration (hours)', y='Calories_Burned (kcal)',
                data=df, alpha=0.4, color='teal', ax=axes[1,0])
axes[1,0].set_title('Session Duration vs Calories')

# Graph 5: Gender Distribution
df['Gender'].value_counts().plot(kind='bar', color=['skyblue','salmon'],
                                  ax=axes[1,1], edgecolor='white')
axes[1,1].set_title('Gender Distribution')
axes[1,1].tick_params(axis='x', rotation=0)

# Graph 6: Avg BPM vs Calories
sns.scatterplot(x='Avg_BPM', y='Calories_Burned (kcal)',
                data=df, alpha=0.4, color='purple', ax=axes[1,2])
axes[1,2].set_title('Avg Heart Rate vs Calories')

plt.tight_layout()
plt.savefig('eda_graphs.png', dpi=100, bbox_inches='tight')
plt.show()
print("✅ EDA graphs saved as 'eda_graphs.png'")

# Graph 7: Correlation Heatmap
plt.figure(figsize=(12, 8))
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f',
            cmap='coolwarm', linewidths=0.5)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=100, bbox_inches='tight')
plt.show()
print("✅ Heatmap saved as 'correlation_heatmap.png'")

# ============================================================
# STEP 3: DATA PREPROCESSING
# ============================================================
print("\n🛠️  STEP 3: Preprocessing...")

le = LabelEncoder()
df['Gender']       = le.fit_transform(df['Gender'])
df['Workout_Type'] = le.fit_transform(df['Workout_Type'])

# Outlier Capping
def cap_outliers(df, col):
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    df[col] = df[col].clip(Q1 - 1.5*IQR, Q3 + 1.5*IQR)
    return df

for col in ['Max_BPM','Avg_BPM','Session_Duration (hours)','Calories_Burned (kcal)']:
    df = cap_outliers(df, col)

print("✅ Encoding + Outlier capping done!")

# ============================================================
# STEP 4: TASK 1 — REGRESSION
# ============================================================
print("\n🤖 STEP 4: Task 1 — Regression Models Training...")

target = 'Calories_Burned (kcal)'
X = df.drop(columns=[target])
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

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
trained_models = {}

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    results.append({'Model': name, 'MAE': round(mae,2),
                    'RMSE': round(rmse,2), 'R2_Score': round(r2,4)})
    trained_models[name] = (model, y_pred)
    status = "✅" if r2 >= 0.80 else "⚠️"
    print(f"  {status} {name:22s} → R²: {r2:.4f}  MAE: {mae:.2f}  RMSE: {rmse:.2f}")

results_df = pd.DataFrame(results).sort_values('R2_Score', ascending=False).reset_index(drop=True)

print("\n📊 MODEL COMPARISON TABLE:")
print(results_df.to_string(index=False))

# Model Comparison Graph
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
colors = sns.color_palette('viridis', len(results_df))

axes[0].barh(results_df['Model'], results_df['R2_Score'], color=colors)
axes[0].set_title('R² Score (அதிகம் = நல்லது ↑)')
axes[0].axvline(x=0.80, color='red', linestyle='--', label='Target: 0.80')
axes[0].legend(); axes[0].set_xlabel('R² Score')

axes[1].barh(results_df['Model'], results_df['MAE'], color=colors)
axes[1].set_title('MAE (குறைவு = நல்லது ↓)')
axes[1].set_xlabel('MAE')

axes[2].barh(results_df['Model'], results_df['RMSE'], color=colors)
axes[2].set_title('RMSE (குறைவு = நல்லது ↓)')
axes[2].set_xlabel('RMSE')

plt.suptitle('Regression Model Comparison', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=100, bbox_inches='tight')
plt.show()
print("✅ Model comparison graph saved!")

# Best Model — Actual vs Predicted
best_name = results_df.iloc[0]['Model']
best_model, y_pred_best = trained_models[best_name]

plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred_best, alpha=0.4, color='steelblue',
            edgecolors='white', linewidth=0.3)
mn, mx = y_test.min(), y_test.max()
plt.plot([mn, mx], [mn, mx], 'r--', lw=2, label='Perfect Line')
plt.xlabel('Actual Calories'); plt.ylabel('Predicted Calories')
plt.title(f'Best Model: {best_name}\nActual vs Predicted')
plt.legend(); plt.tight_layout()
plt.savefig('actual_vs_predicted.png', dpi=100, bbox_inches='tight')
plt.show()

# Feature Importance
rf = trained_models['Random Forest'][0]
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(8, 6))
importances.plot(kind='barh', color='teal')
plt.title('Feature Importance — Random Forest\n(எந்த feature அதிக முக்கியம்?)')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=100, bbox_inches='tight')
plt.show()
print("✅ Feature importance graph saved!")

# ============================================================
# STEP 5: TASK 2 — CLUSTERING
# ============================================================
print("\n🔵 STEP 5: Task 2 — Clustering...")

df_cluster = df.drop(columns=['Calories_Burned (kcal)', 'Workout_Type'], errors='ignore')
scaler_c   = StandardScaler()
X_sc_c     = scaler_c.fit_transform(df_cluster)

# PCA
pca   = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_sc_c)
print(f"PCA Variance Explained: {pca.explained_variance_ratio_.sum()*100:.1f}%")

# Elbow + Silhouette
inertias, sil_scores = [], []
K_range = range(2, 10)
for k in K_range:
    km     = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_pca)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_pca, labels))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(K_range, inertias, 'bo-')
axes[0].set_title('Elbow Method\n(Bend ஆகும் இடம் = Best K)')
axes[0].set_xlabel('K'); axes[0].set_ylabel('Inertia')

axes[1].plot(K_range, sil_scores, 'rs-')
axes[1].axhline(y=0.15, color='green', linestyle='--', label='Min: 0.15')
axes[1].set_title('Silhouette Score\n(அதிகம் = நல்லது)')
axes[1].set_xlabel('K'); axes[1].set_ylabel('Silhouette Score')
axes[1].legend()
plt.tight_layout()
plt.savefig('elbow_silhouette.png', dpi=100, bbox_inches='tight')
plt.show()

best_k     = list(K_range)[sil_scores.index(max(sil_scores))]
kmeans     = KMeans(n_clusters=best_k, random_state=42, n_init=10)
clust_lbls = kmeans.fit_predict(X_pca)
final_sil  = silhouette_score(X_pca, clust_lbls)
print(f"✅ Best K = {best_k}  |  Silhouette Score = {final_sil:.4f}")

# Cluster Visualization
plt.figure(figsize=(9, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clust_lbls,
                      cmap='tab10', alpha=0.6,
                      edgecolors='white', linewidth=0.3, s=30)
plt.colorbar(scatter, label='Cluster')
plt.title(f'KMeans Clustering — {best_k} Workout Clusters (PCA Space)')
plt.xlabel('PCA 1'); plt.ylabel('PCA 2')
plt.tight_layout()
plt.savefig('cluster_visualization.png', dpi=100, bbox_inches='tight')
plt.show()

# Cluster Profile
df_analysis = df.copy()
df_analysis['Cluster'] = clust_lbls
profile = df_analysis.groupby('Cluster')[
    ['Age','Weight (kg)','Session_Duration (hours)',
     'Avg_BPM','Fat_Percentage','Calories_Burned (kcal)']
].mean().round(2)
print("\n📋 CLUSTER PROFILE:")
print(profile)

# Cluster Bar Charts
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
cols   = ['Session_Duration (hours)', 'Avg_BPM', 'Calories_Burned (kcal)']
titles = ['Avg Session Duration', 'Avg Heart Rate', 'Avg Calories Burned']
clrs   = ['steelblue', 'salmon', 'mediumseagreen']
cp     = df_analysis.groupby('Cluster')[cols].mean()
for ax, col, title, clr in zip(axes, cols, titles, clrs):
    cp[col].plot(kind='bar', ax=ax, color=clr, edgecolor='white')
    ax.set_title(title); ax.set_xlabel('Cluster')
    ax.tick_params(axis='x', rotation=0)
plt.suptitle('Cluster Profiles', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('cluster_profiles.png', dpi=100, bbox_inches='tight')
plt.show()
print("✅ Cluster graphs saved!")

# ============================================================
# STEP 6: FINAL SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("📊 FINAL PROJECT SUMMARY")
print("=" * 60)

print("\n🔵 TASK 1 — REGRESSION:")
print(results_df[['Model','R2_Score','MAE','RMSE']].to_string(index=False))
best_r2 = results_df.iloc[0]['R2_Score']
print(f"\n🏆 Best Model : {results_df.iloc[0]['Model']}")
print(f"   R² Score   : {best_r2}")
print(f"   Status     : {'✅ TARGET ACHIEVED (≥ 0.80)!' if best_r2 >= 0.80 else '⚠️  Below 0.80 — needs tuning'}")

print("\n🔵 TASK 2 — CLUSTERING:")
print(f"   Best K         : {best_k}")
print(f"   Silhouette     : {final_sil:.4f}")
print(f"   Status         : {'✅ TARGET ACHIEVED (≥ 0.15)!' if final_sil >= 0.15 else '⚠️  Below 0.15'}")

print("\n💼 SAVED FILES:")
for f in ['eda_graphs.png','correlation_heatmap.png','model_comparison.png',
          'actual_vs_predicted.png','feature_importance.png',
          'elbow_silhouette.png','cluster_visualization.png','cluster_profiles.png']:
    print(f"   📁 {f}")

print("\n✅ PROJECT COMPLETE! 🎉")
print("=" * 60)
