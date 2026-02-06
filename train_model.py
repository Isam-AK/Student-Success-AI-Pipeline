import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1. THE SQL PART: Fetch data from our database
conn = sqlite3.connect('student_data.db')
df = pd.read_sql_query("SELECT * FROM study_stats", conn)
conn.close()

# 2. PRE-PROCESSING: Convert 'Major' (text) into numbers so the AI understands it
df = pd.get_dummies(df, columns=['major'])

# 3. DEFINE FEATURES AND TARGET
# We want to predict 'final_exam_score' based on the other columns
X = df.drop(['student_id', 'final_exam_score'], axis=1)
y = df['final_exam_score']

# 4. SPLIT DATA: 80% for training, 20% for testing the AI's "honesty"
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. TRAIN THE MODEL (Scikit-learn keyword!)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. EVALUATE
predictions = model.predict(X_test)
error = mean_absolute_error(y_test, predictions)

print(f"✅ AI Model Trained!")
print(f"📊 Average prediction error: {error:.2f} marks.")

import joblib
joblib.dump(model, 'sklearn_model.pkl')
print("💾 Scikit-learn model saved!")