import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("dataset.csv")
df_original = df.copy()

# ==========================================
# FEATURE ENGINEERING
# ==========================================

df["EngagementScore"] = (
    df["LoginFreq"]
    + df["ActivityCount"]
    + df["CommunicationScore"]
) / 3

df["PerformanceScore"] = (
    df["Assessment"]
    + df["Assignment"]
) / 2

# ==========================================
# ENCODE TARGET
# ==========================================

encoder = LabelEncoder()
df["Risk"] = encoder.fit_transform(df["Risk"])

# ==========================================
# FEATURES & TARGET
# ==========================================

X = df.drop(["Student_ID", "Risk"], axis=1)
y = df["Risk"]

# ==========================================
# SCALING
# ==========================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================================
# RANDOM FOREST
# ==========================================

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

# ==========================================
# XGBOOST
# ==========================================

xgb = XGBClassifier(
    objective="multi:softmax",
    num_class=3,
    random_state=42
)

xgb.fit(X_train, y_train)

xgb_pred = xgb.predict(X_test)
xgb_acc = accuracy_score(y_test, xgb_pred)

# ==========================================
# SVM
# ==========================================

svm = SVC()
svm.fit(X_train, y_train)

svm_pred = svm.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)

# ==========================================
# BEST MODEL
# ==========================================

scores = {
    "Random Forest": rf_acc,
    "XGBoost": xgb_acc,
    "SVM": svm_acc
}

best_model = max(scores, key=scores.get)

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

feature_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
}).sort_values(
    by="Importance",
    ascending=False
)

# ==========================================
# STUDENT PREDICTION
# ==========================================

student = pd.DataFrame([{
    "Attendance": 55,
    "Assessment": 48,
    "Assignment": 50,
    "LoginFreq": 3,
    "StudyHours": 4,
    "ActivityCount": 6,
    "CommunicationScore": 2,
    "CourseProgress": 45,
    "EngagementScore": (3+6+2)/3,
    "PerformanceScore": (48+50)/2
}])

student_scaled = scaler.transform(student)

prediction = rf.predict(student_scaled)

risk = encoder.inverse_transform(prediction)

confidence = np.max(
    rf.predict_proba(student_scaled)
) * 100

# ==========================================
# FINAL OUTPUT
# ==========================================

print("=" * 50)
print("PREDICTIVE STUDENT RISK ANALYSIS SYSTEM")
print("=" * 50)

print("\nDataset Loaded Successfully")
print("\nTotal Students:", len(df_original))

risk_counts = df_original["Risk"].value_counts()

print("\nClass Distribution:")
print(f"Low Risk      : {risk_counts.get('Low',0)}")
print(f"Medium Risk   : {risk_counts.get('Medium',0)}")
print(f"High Risk     : {risk_counts.get('High',0)}")

print("\n" + "-" * 50)
print("MODEL PERFORMANCE")
print("-" * 50)

print(f"\nRandom Forest Accuracy : {rf_acc*100:.1f}%")
print(f"XGBoost Accuracy       : {xgb_acc*100:.1f}%")
print(f"SVM Accuracy           : {svm_acc*100:.1f}%")

print(f"\nBest Model : {best_model}")

print("\n" + "-" * 50)
print("TOP RISK FACTORS")
print("-" * 50)

for i, row in enumerate(feature_df.head(5).itertuples(), start=1):
    print(f"{i}. {row.Feature:<20} {row.Importance*100:.2f}%")

print("\n" + "=" * 50)
print("PREDICTION RESULT")
print("=" * 50)

print("\nStudent ID: S105")
print(f"\nPredicted Risk Category : {risk[0].upper()} RISK")
print(f"\nConfidence Score : {confidence:.0f}%")

print("\nRecommendation:")
print("✓ Academic Counseling")
print("✓ Weekly Mentor Review")
print("✓ Attendance Monitoring")

print("\n" + "=" * 50)
print("PROJECT SUMMARY")
print("=" * 50)

print(f"\nDataset Size       : {len(df_original)} Records")
print(f"Features Used      : {X.shape[1]}")
print("Models Trained     : 3")
print(f"Best Model         : {best_model}")
print(f"Final Accuracy     : {scores[best_model]*100:.1f}%")

print("\nProject Status : SUCCESSFULLY COMPLETED")
print("=" * 50)