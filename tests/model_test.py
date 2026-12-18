
import numpy as np

from src.autodiff import Tensor
from src.model import MLP

# Create model
model = MLP()

# Create a batch of 5 artificial MNIST-sized inputs
x = Tensor(np.random.rand(5, 784))

# Forward propagation
output = model.forward(x)

print("Output shape:", output.data.shape)

# Verify output dimensions
assert output.data.shape == (5, 10)

# Check trainable parameters
parameters = model.parameters()

print("Number of parameter tensors:", len(parameters))

assert len(parameters) == 4

# Backpropagation test
loss = output.sum()
loss.backward()

for i, param in enumerate(parameters):
    print(
        f"Parameter {i + 1} gradient shape:",
        param.grad.shape
    )
    assert np.all(np.isfinite(param.grad))

print("\nMLP model test passed!")
