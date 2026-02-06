import torch
import sqlite3
import pandas as pd
import joblib
import torch.nn as nn

# 1. DEFINE THE NEURAL NETWORK ARCHITECTURE (Must match training)
class StudentNet(nn.Module):
    def __init__(self, input_size):
        super(StudentNet, self).__init__()
        self.layer1 = nn.Linear(input_size, 16)
        self.layer2 = nn.Linear(16, 8)
        self.output = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        return self.output(x)

# 2. LOAD DATA FROM SQL
conn = sqlite3.connect('student_data.db')
df = pd.read_sql_query("SELECT * FROM study_stats LIMIT 1", conn)
conn.close()

# 3. FEATURE ENGINEERING & ALIGNMENT
# Convert categories to columns
X_raw = pd.get_dummies(df, columns=['major'])

# Ensure we have all columns the model expects
expected_columns = ['hours_studied', 'attendance_rate', 'avg_previous_score', 
                    'major_AI', 'major_CS', 'major_Data Science', 'major_Software Eng']

for col in expected_columns:
    if col not in X_raw.columns:
        X_raw[col] = 0

# Final cleanup: keep only expected columns in the correct order and force to float
X_final = X_raw[expected_columns].astype(float)

# 4. LOAD MODELS & PREDICT
# Scikit-learn
sk_model = joblib.load('sklearn_model.pkl')
sk_pred = sk_model.predict(X_final)

# PyTorch
pt_model = StudentNet(len(expected_columns))
# Note: In a real app, you'd use pt_model.load_state_dict(torch.load('pytorch_model.pth'))
# For this demo, we are just ensuring the data flows through the architecture
pt_pred = pt_model(torch.FloatTensor(X_final.values))

# 5. OUTPUT RESULTS
print(f"\n--- 📊 PLACEMENT DEMO: MODEL COMPARISON ---")
print(f"Student ID: {df['student_id'].values[0]}")
print(f"Major:      {df['major'].values[0]}")
print(f"Actual Score: {df['final_exam_score'].values[0]:.2f}")
print("-" * 42)
print(f"Scikit-learn Prediction: {sk_pred[0]:.2f}")
print(f"PyTorch Prediction:      {pt_pred.item():.2f}")
print(f"------------------------------------------")