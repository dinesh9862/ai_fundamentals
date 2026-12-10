import torch
import torch.nn as nn
import torch.optim as optim

# Check for GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {device}")

# Training data (learns y = 3x + 2)
X = torch.tensor([[1.0], [2.0], [3.0], [4.0]], device=device)
y = torch.tensor([[5.0], [8.0], [11.0], [14.0]], device=device)

# Simple 2-layer neural network
model = nn.Sequential(
    nn.Linear(1, 16),
    nn.ReLU(),
    nn.Linear(16, 1)
).to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.05)

# Train for 250 steps
for epoch in range(250):
    optimizer.zero_grad()
    loss = criterion(model(X), y)
    loss.backward()
    optimizer.step()

# Test multiple new numbers at once
# Expected answers for y = 3x + 2:
# x=5 -> 17 | x=10 -> 32 | x=0 -> 2 | x=-2 -> -4
test_numbers = torch.tensor([[5.0], [10.0], [0.0], [-2.0]], device=device)

with torch.no_grad():  # Turns off training mode for faster testing
    predictions = model(test_numbers)

for x_val, pred in zip(test_numbers, predictions):
    print(f"Input x = {x_val.item():>4.1f}  -->  Predicted y = {pred.item():.2f}")
