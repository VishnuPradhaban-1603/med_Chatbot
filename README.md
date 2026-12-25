# Medical Chatbot API

A small demo that reads a description of symptoms and suggests which of 24
conditions it matches best, with short general advice.

> **This is a learning project, not medical advice.** It only knows 24
> conditions and can be confidently wrong. It does not recognise emergencies
> such as heart attacks. In an emergency, call your local emergency number.

## Credits

This project builds on [Medical_chatbot](https://github.com/Monsurat-Onabajo/Medical_chatbot)
by Monsurat Onabajo. The training notebook, trained model, dataset file and
advice texts come from that project, which also has a
[live demo](https://huggingface.co/spaces/OnabajoMonsurat/Medical_Diagnosis_Chatbot).

This repository adds a FastAPI web API, a "not sure" answer for unclear
messages, a training script and tests.

## Example

Request to `POST /predict`:

```json
{"message": "I have an itchy red rash with dry scaly patches on my elbows"}
```

Response:

```json
{
  "prediction": "Psoriasis",
  "score": 0.926,
  "advice": "Moisturize, use prescribed creams, and avoid triggers. Consult a dermatologist for effective management.",
  "disclaimer": "This is a demo, not medical advice. ..."
}
```

If no condition scores at least 0.5, `prediction` is `null` and the reply asks for more detail.

## Setup

Needs Python 3.10 or newer. Run these from the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python -m med_chatbot.server
```

Open <http://localhost:8000/docs> to try it in your browser. The first start
downloads two small word lists from NLTK.

## How it works

1. **Clean the text:** split it into words, drop common ones such as "the", and shorten the rest to their stems ("itching" becomes "itch").
2. **Turn it into numbers:** TF-IDF gives each of 1,080 known words a weight. Rarer words count more.
3. **Predict:** a small neural network (an RNN built with PyTorch) scores all 24 conditions.
4. **Answer:** return the best match with its advice, or say it isn't sure.

## Accuracy

On the 173 test descriptions, the API is right on 170, unsure on 2 and wrong on 1.

Expect worse results in real use. The dataset has only about 1,150 different
descriptions, and many are reworded versions of each other, so the test is
easier than real messages. For example, "I have a headache" gives Hypertension
with a score of 0.93.

## Train a new model

```bash
python -m med_chatbot.train models/new_model.pth
```

To use it, replace `models/symptom_model.pth` with the new file.

## Test

```bash
pytest
```

## Project layout

| Path | Contents |
|---|---|
| `src/med_chatbot/server.py` | Web API |
| `src/med_chatbot/predictor.py` | Turns a message into a prediction |
| `src/med_chatbot/model.py` | The neural network |
| `src/med_chatbot/text.py` | Text cleaning and TF-IDF |
| `src/med_chatbot/train.py` | Training script |
| `src/med_chatbot/data.py` | Loads the data files |
| `data/` | Dataset, condition names and advice |
| `models/` | Trained model |
| `notebooks/` | The original training notebook, kept for reference. It expects the old file layout |
| `tests/` | Tests |

## Ideas for later

- Recognise emergency symptoms and answer with clear instructions
- A chat page in the browser
- More conditions and more varied training data

## Branches

- `main`: stable code
- `development`: finished work is merged and tested here first

Create a branch from `development` for each change and open a pull request into
`development`. When it is tested, open one from `development` to `main`.
