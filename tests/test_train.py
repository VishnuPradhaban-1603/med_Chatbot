from med_chatbot.train import train


def test_training_learns():
    _, score = train(epochs=30)
    assert score > 0.5  # guessing would give about 0.04
