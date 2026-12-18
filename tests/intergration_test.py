
import numpy as np

from src.autodiff import Tensor
from src.model import MLP
from src.optimizers import Adam

# 1. Create a model
model = MLP(
    input_size=784,
    hidden_size=128,
    output_size=10
)

# 2. Create masks (all connections active)
masks = [
    model.layer1.weight_mask,
    None,
    model.layer2.weight_mask,
    None
]

# 3. Initialize mask-aware Adam
optimizer = Adam(
    model.parameters(),
    learning_rate=0.001,
    masks=masks
)

# 4. Prepare a small batch
X = np.random.randn(4, 784).astype(np.float32)

# 5. Forward pass
output = model.forward(Tensor(X))

assert output.data.shape == (4, 10)
assert np.all(np.isfinite(output.data))

# 6. Backward pass
loss = output.mean()

optimizer.zero_grad()
loss.backward()

# 7. Optimizer update
optimizer.step()

# 8. Verify masks remain unchanged
assert np.all(model.layer1.weight_mask == 1)
assert np.all(model.layer2.weight_mask == 1)

# 9. Verify weights remain finite
for parameter in model.parameters():
    assert np.all(np.isfinite(parameter.data))

print("Forward pass: PASSED")
print("Backward pass: PASSED")
print("Mask-aware Adam: PASSED")
print("All-ones mask verification: PASSED")
print("ALL INTEGRATION TESTS PASSED!")
