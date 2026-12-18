
import numpy as np

from src.autodiff import Tensor
from src.losses import cross_entropy

# Three samples, three classes
logits = Tensor([
    [2.0, 1.0, 0.1],
    [0.5, 2.5, 0.3],
    [0.2, 0.4, 2.0]
])

# Correct labels: 0, 1, 2
targets = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0]
])

loss = cross_entropy(logits, targets)

print("Cross-Entropy Loss:", loss.data)

loss.backward()

print("\nGradient shape:", logits.grad.shape)
print("Gradients:\n", logits.grad)

assert loss.data.shape == ()
assert logits.grad.shape == (3, 3)
assert np.all(np.isfinite(logits.grad))

print("\nLoss function test passed!")
