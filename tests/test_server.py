import pytest
from fastapi.testclient import TestClient

from med_chatbot.server import DISCLAIMER, create_app


@pytest.fixture
def client(predictor):
    return TestClient(create_app(predictor))


def test_predict(client):
    reply = client.post("/predict", json={"message": "My joints are stiff and swollen, it hurts to walk"}).json()
    assert reply["prediction"] and reply["advice"]
    assert reply["disclaimer"] == DISCLAIMER


def test_asks_for_detail_instead_of_guessing(client):
    reply = client.post("/predict", json={"message": "hello!"}).json()
    assert reply["prediction"] is None
    assert "more detail" in reply["advice"]


@pytest.mark.parametrize("body", [{}, {"message": ""}, {"message": "a" * 2001}])
def test_invalid_requests(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_root(client):
    assert client.get("/").json()["disclaimer"] == DISCLAIMER
