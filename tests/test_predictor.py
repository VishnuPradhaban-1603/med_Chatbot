import pytest

from med_chatbot.data import load_advice, load_class_names, load_split


def test_every_condition_has_a_name_and_advice():
    names = load_class_names()
    assert len(names) == 24
    assert set(names) == set(load_advice()) == set(load_split()[0]["label"])


def test_saved_model_accuracy(predictor):
    _, test = load_split()
    results = [predictor.predict(text) for text in test["text"]]
    correct = sum(r is not None and r.condition == label for r, label in zip(results, test["label"]))
    assert correct / len(test) > 0.95


def test_example_from_the_notebook(predictor):
    result = predictor.predict("I have been having burning pain anytime i am peeing, what could be the issue?")
    assert result.condition == "urinary tract infection"
    assert 0 < result.score <= 1


@pytest.mark.parametrize("message", [
    "", "...", "hello!", "qwerty zxcvb", "my car won't start",
    "I have crushing chest pain and my left arm is numb",  # not one of the 24 conditions
])
def test_unclear_messages_get_no_prediction(predictor, message):
    assert predictor.predict(message) is None
