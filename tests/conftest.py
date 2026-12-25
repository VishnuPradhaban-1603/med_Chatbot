import pytest

from med_chatbot.predictor import Predictor


@pytest.fixture(scope="session")
def predictor():
    return Predictor()
