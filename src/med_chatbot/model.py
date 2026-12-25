"""The neural network."""
from torch import nn


class SymptomModel(nn.Module):
    """A small RNN. The sizes and layer names must match the saved model file."""

    def __init__(self, input_size=1080, hidden_size=240, output_size=24):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        """x: (batch, input_size). Each text is a sequence of length one."""
        hidden, _ = self.rnn(x.unsqueeze(1))
        return self.output(hidden.squeeze(1))
