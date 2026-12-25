"""Web API: python -m med_chatbot.server"""
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

from med_chatbot.predictor import Predictor

DISCLAIMER = ("This is a demo, not medical advice. See a doctor for a diagnosis. "
              "In an emergency, call your local emergency number.")
NOT_SURE = ("I can't match this to a condition I know. Describe your symptoms in more detail, "
            "or see a doctor if you are worried.")


class ChatQuery(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


def create_app(predictor):
    app = FastAPI(title="Medical Chatbot API", description=DISCLAIMER)

    @app.get("/")
    def root():
        return {"message": "Welcome to the Medical Chatbot API. Try it at /docs", "disclaimer": DISCLAIMER}

    @app.post("/predict")
    def predict(query: ChatQuery):
        result = predictor.predict(query.message)
        if result is None:
            return {"prediction": None, "score": None, "advice": NOT_SURE, "disclaimer": DISCLAIMER}
        return {"prediction": result.condition, "score": result.score,
                "advice": result.advice, "disclaimer": DISCLAIMER}

    return app


if __name__ == "__main__":
    uvicorn.run(create_app(Predictor()), host="127.0.0.1", port=8000)
