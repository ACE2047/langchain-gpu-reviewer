"""Anti-pattern: accumulates loss tensors on GPU, no .item(), no autocast, no zero_grad placement."""
import torch
import torch.nn as nn


def train(model: nn.Module, loader, epochs: int = 3):
    optim = torch.optim.SGD(model.parameters(), lr=1e-3)
    losses = []
    for epoch in range(epochs):
        total = torch.tensor(0.0, device="cuda")
        for x, y in loader:
            x = x.cuda()
            y = y.cuda()
            out = model(x)
            loss = nn.functional.cross_entropy(out, y)
            loss.backward()
            optim.step()
            optim.zero_grad()
            total = total + loss
            losses.append(loss)
        print(f"epoch {epoch} total {total}")
    return losses
