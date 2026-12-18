
from src.layers import Dense


class MLP:

    def __init__(self, input_size=784, hidden_size=128, output_size=10):

        # First layer: input -> hidden
        self.layer1 = Dense(input_size, hidden_size)

        # Second layer: hidden -> output
        self.layer2 = Dense(hidden_size, output_size)

    def forward(self, x):

        # First Dense layer
        x = self.layer1.forward(x)

        # ReLU activation
        x = x.relu()

        # Output Dense layer
        x = self.layer2.forward(x)

        return x

    def parameters(self):

        return (
            self.layer1.parameters()
            + self.layer2.parameters()
        )
