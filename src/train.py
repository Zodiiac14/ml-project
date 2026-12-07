
import torch
from torch import nn

torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Device: {device}")

X = torch.randn(1000, 1).to(device)
y = 3 * X + 2 + 0.1 * torch.randn_like(X)

model = nn.Linear(1, 1).to(device)

criterion = nn.MSELoss()
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.1
)

for epoch in range(100):

    predictions = model(X)

    loss = criterion(predictions, y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1:3d} | "
            f"Loss: {loss.item():.6f}"
        )

print(f"Weight: {model.weight.item():.4f}")
print(f"Bias:   {model.bias.item():.4f}")