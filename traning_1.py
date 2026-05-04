import torch
import torch.nn as nn
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# 1. Load Boston Housing Dataset
print("Loading Boston dataset...")
boston = fetch_openml(name='boston', version=1, as_frame=True, parser='auto')
print("\nDataset Head:")
print(boston.frame.head())
print("\n")
X, y = boston.data.values, boston.target.values

# 2. Preprocess (Split & Scale)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = torch.tensor(scaler.fit_transform(X_train), dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
X_test  = torch.tensor(scaler.transform(X_test), dtype=torch.float32)

# 3. Model: Linear Regression using a Neural Network Layer
model = nn.Linear(X_train.shape[1], 1)
optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
loss_fn = nn.MSELoss()

# 4. Train the Model
print("Training the model...")
for epoch in range(1000):
    pred = model(X_train)
    loss = loss_fn(pred, y_train)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# 5. Test and Display Results
print("\n--- Testing Actual vs Predicted (Sample of 5) ---")
with torch.no_grad():
    predictions = model(X_test)
    for i in range(5):
        actual = y_test[i]
        predicted = predictions[i].item()
        print(f"House {i+1} | Actual Price: {actual:<5.1f} | Predicted Price: {predicted:.1f}")