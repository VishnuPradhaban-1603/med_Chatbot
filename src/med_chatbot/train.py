"""Train a new model: python -m med_chatbot.train new_model.pth"""
import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from med_chatbot.data import load_class_names, load_split
from med_chatbot.model import SymptomModel
from med_chatbot.text import fit_vectorizer, to_tensor


def accuracy(model, x, y):
    model.eval()
    with torch.inference_mode():
        return (model(x).argmax(dim=1) == y).float().mean().item()


def train(epochs=500, seed=42):
    """Return (model, accuracy on the test texts)."""
    torch.manual_seed(seed)
    names = load_class_names()
    train_data, test_data = load_split()
    vectorizer = fit_vectorizer(train_data["text"])

    def tensors(data):
        return to_tensor(vectorizer, data["text"]), torch.tensor([names.index(label) for label in data["label"]])

    loader = DataLoader(TensorDataset(*tensors(train_data)), batch_size=32, shuffle=True)
    model = SymptomModel(input_size=len(vectorizer.vocabulary_), output_size=len(names))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_function = nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_function(model(x), y)
            loss.backward()
            optimizer.step()
        if epoch % 50 == 0:
            print(f"Epoch {epoch}: loss {loss.item():.4f}")
    return model, accuracy(model, *tensors(test_data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="where to save the model")
    parser.add_argument("--epochs", type=int, default=500)
    args = parser.parse_args()
    trained, score = train(args.epochs)
    torch.save(trained.state_dict(), args.output)
    print(f"Test accuracy: {score:.1%}. Saved to {args.output}")
