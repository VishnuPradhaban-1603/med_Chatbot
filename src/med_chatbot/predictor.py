"""Predict a condition from a description of symptoms."""
from dataclasses import dataclass

import torch

from med_chatbot.data import MODEL_FILE, load_advice, load_class_names, load_split
from med_chatbot.model import SymptomModel
from med_chatbot.text import fit_vectorizer, to_tensor

# The model always picks one of its 24 conditions, even for "hello". A low
# score means the text matches none of them well.
MIN_SCORE = 0.5


@dataclass(frozen=True)
class Prediction:
    condition: str
    score: float
    advice: str


class Predictor:
    def __init__(self, model_file=MODEL_FILE):
        self.class_names = load_class_names()
        self.advice = load_advice()
        train, _ = load_split()
        # The model only understands the vocabulary of its training texts.
        self.vectorizer = fit_vectorizer(train["text"])
        self.model = SymptomModel(input_size=len(self.vectorizer.vocabulary_), output_size=len(self.class_names))
        self.model.load_state_dict(torch.load(model_file, map_location="cpu", weights_only=True))
        self.model.eval()

    def predict(self, message):
        """Return a Prediction, or None if no condition scores at least MIN_SCORE."""
        x = to_tensor(self.vectorizer, [message])
        with torch.inference_mode():
            scores = torch.softmax(self.model(x)[0], dim=0)
        best = int(scores.argmax())
        if scores[best] < MIN_SCORE:
            return None
        name = self.class_names[best]
        return Prediction(name, round(float(scores[best]), 3), self.advice[name])
