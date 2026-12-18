
import numpy as np
from src.autodiff import Tensor


class Dense:

    def __init__(self, input_size, output_size):

        self.weights = Tensor(
            np.random.randn(input_size, output_size)
            * np.sqrt(2.0 / input_size)
        )

        self.bias = Tensor(
            np.zeros((1, output_size))
        )


        self.weight_mask = np.ones(
            (input_size, output_size)
        )

    def forward(self, x):

        # Apply mask before performing matrix multiplication.
        effective_weights = self.weights * self.weight_mask

        return (x @ effective_weights) + self.bias

    def parameters(self):

        return [self.weights, self.bias]
