"""Turn text into numbers the model understands."""
import warnings

import nltk
import torch
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer

stemmer = SnowballStemmer(language="english")


def download_language_data():
    """Fetch NLTK's word lists the first time they are needed."""
    for path, name in (("tokenizers/punkt_tab", "punkt_tab"), ("corpora/stopwords", "stopwords")):
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


def tokenize(text):
    """Split into words and shorten each to its stem: "itching" -> "itch"."""
    return [stemmer.stem(token) for token in word_tokenize(text)]


def fit_vectorizer(texts):
    download_language_data()
    # token_pattern=None: we use our own tokenizer instead.
    vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, stop_words=stopwords.words("english"))
    with warnings.catch_warnings():
        # Stop words aren't stemmed, which scikit-learn warns about. Stemming
        # them would change the vocabulary the saved model was trained with.
        warnings.filterwarnings("ignore", message="Your stop_words may be inconsistent")
        return vectorizer.fit(texts)


def to_tensor(vectorizer, texts):
    return torch.tensor(vectorizer.transform(texts).toarray(), dtype=torch.float32)
