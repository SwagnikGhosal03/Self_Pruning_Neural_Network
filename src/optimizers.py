
import numpy as np


class Adam:

    def __init__(
        self,
        parameters,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
        masks=None
    ):

        self.parameters = parameters

        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        self.t = 0

        # Masks correspond to parameters.
        # None means that the parameter is unmasked.
        self.masks = masks if masks is not None else [
            None for _ in parameters
        ]

        if len(self.masks) != len(self.parameters):
            raise ValueError("Masks and parameters must have equal lengths.")

        self.m = [
            np.zeros_like(param.data)
            for param in parameters
        ]

        self.v = [
            np.zeros_like(param.data)
            for param in parameters
        ]

    def step(self):

        self.t += 1

        for i, param in enumerate(self.parameters):

            g = param.grad
            mask = self.masks[i]

            if mask is not None:

                if mask.shape != param.data.shape:
                    raise ValueError("Mask shape must match parameter shape.")

                # Ignore gradients of inactive weights.
                g = g * mask

                # Reset stale Adam moments for inactive weights.
                self.m[i] *= mask
                self.v[i] *= mask

            # Update first moment.
            self.m[i] = (
                self.beta1 * self.m[i]
                + (1 - self.beta1) * g
            )

            # Update second moment.
            self.v[i] = (
                self.beta2 * self.v[i]
                + (1 - self.beta2) * (g ** 2)
            )

            # Bias correction.
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            # Calculate Adam update.
            update = (
                self.lr * m_hat
                / (np.sqrt(v_hat) + self.epsilon)
            )

            # Apply update only to active weights.
            if mask is not None:
                param.data -= update * mask
            else:
                param.data -= update

    def zero_grad(self):

        for param in self.parameters:
            param.zero_grad()
