import torch
import torch.nn as nn
import torch.optim as optim
import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. LOAD DATA FROM SQL
conn = sqlite3.connect('student_data.db')
df = pd.read_sql_query("SELECT * FROM study_stats", conn)
conn.close()

# 2. PREPROCESS (Neural Networks are picky about formatting)
df = pd.get_dummies(df, columns=['major'])
X = df.drop(['student_id', 'final_exam_score'], axis=1).values
y = df['final_exam_score'].values.reshape(-1, 1)

# Scaling is CRITICAL for PyTorch
scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Convert to PyTorch Tensors
X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)
y_train = torch.FloatTensor(y_train)
y_test = torch.FloatTensor(y_test)

# 3. DEFINE THE NEURAL NETWORK
class StudentNet(nn.Module):
    def __init__(self, input_size):
        super(StudentNet, self).__init__()
        self.layer1 = nn.Linear(input_size, 16) # Hidden layer 1
        self.layer2 = nn.Linear(16, 8)          # Hidden layer 2
        self.output = nn.Linear(8, 1)           # Output (The Score)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        return self.output(x)

model = StudentNet(X_train.shape[1])
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 4. TRAIN
print("🚀 Training Neural Network...")
for epoch in range(100):
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 20 == 0:
        print(f'Epoch [{epoch+1}/100], Loss: {loss.item():.4f}')

print("✅ PyTorch Model Complete!")



# Save the model's 'weights'
torch.save(model.state_dict(), 'pytorch_model.pth')
print("💾 PyTorch model saved!")