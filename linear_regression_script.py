import torch

torch.manual_seed(42)
X = torch.randn(100,1)
true_w, true_b = 3.0, 2.0 
Y = true_w * X + true_b + torch.randn(100, 1) * 0.1

w = torch.randn(1, 1, requires_grad=True)
b = torch.randn(1, 1, requires_grad=True)

learning_rate = 0.1
optimizer = torch.optim.SGD([w, b], lr=learning_rate)


epochs = 100
for epoch in range(epochs):
    Y_pred = X * w + b

    loss = ((Y_pred - Y) ** 2).mean()

    loss.backward()

    optimizer.step()

    optimizer.zero_grad()

    if(epoch + 1) % 20 == 0:
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {loss.item():.4f} | Learned w: "
              f"{w.item():.2f}, b: {b.item():.2f}")

print(
    f"\n Final learned parameters -> w: {w.item():.2f} (Target: 3.0), b:"
    f"{b.item():.2f} (Target: 2.0)"
    
)
