
import numpy as np

from src.autodiff import Tensor
from src.optimizers import Adam

w = Tensor([2.0, -3.0])

optimizer = Adam(
    [w],
    learning_rate=0.1
)

initial_weights = w.data.copy()

loss = (w ** 2).sum()

optimizer.zero_grad()
loss.backward()
optimizer.step()

print("Initial weights:", initial_weights)
print("Updated weights:", w.data)

# Check weights actually changed
assert not np.array_equal(initial_weights, w.data)

# Check optimizer timestep
assert optimizer.t == 1

# Second optimization step
optimizer.zero_grad()

loss = (w ** 2).sum()
loss.backward()
optimizer.step()

print("Weights after second step:", w.data)

assert optimizer.t == 2

# Check gradients can be reset
optimizer.zero_grad()

assert np.all(w.grad == 0)

print("\nAdam optimizer test passed!")
