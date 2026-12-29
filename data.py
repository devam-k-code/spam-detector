# loads the messages. see the README for where each file comes from
import re
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

DATA = Path(__file__).parent / "data"


def load(*files):
    # some messages are in there more than once, so only keep the first
    messages = {}
    for file in files:
        for line in (DATA / file).read_text(encoding="utf-8").splitlines():
            label, text = line.split("\t", 1)
            key = " ".join(text.lower().split())
            if key not in messages:
                messages[key] = (text, label == "spam")
    texts = np.array([text for text, spam in messages.values()], dtype=object)
    is_spam = np.array([spam for text, spam in messages.values()])
    return texts, is_spam


def load_real():
    return load("sms.tsv", "newer.tsv")


def group_similar(texts):
    # spammers send the same message again with a different phone number. those copies
    # get the same group number, so they can't end up in both training and testing
    no_digits = [re.sub(r"\d", "0", text.lower()) for text in texts]
    words = TfidfVectorizer(token_pattern=r"\w+").fit_transform(no_digits)
    similarity = words @ words.T    # 1 = same words, 0 = nothing in common
    return connected_components(similarity > 0.6)[1]
