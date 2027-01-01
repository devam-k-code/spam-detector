import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline, make_union

from data import group_similar

FALSE_ALARMS = 0.002   # ok to flag 1 in 500 normal messages by mistake


def format_score(score):
    return np.format_float_positional(score, min_digits=2)


def clean(text):
    # the exact link or price doesn't matter, only that there is one
    text = text.lower()
    text = re.sub(r"https?:\S+|www\.\S+|[\w.-]+\.[a-z]{2,}/\S*", " LINK ", text)
    text = re.sub(r"[£$€]\s?\d[\d,.]*", " MONEY ", text)
    text = re.sub(r"\d{5,}", " LONGNUMBER ", text)
    text = re.sub(r"\d+", " NUMBER ", text)
    return text


def make_model():
    words = TfidfVectorizer(preprocessor=clean, token_pattern=r"\w+|[!?£$€]",
                            ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    # pieces of words, because spam is full of typos like "prescripiton"
    pieces = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
    # balanced, because there is a lot less spam than normal messages
    return make_pipeline(make_union(words, pieces),
                         LogisticRegression(alpha=0.03, class_weight="balanced", max_iter=2000))


class SpamDetector:
    def fit(self, texts, is_spam):
        self.limit = find_limit(texts, is_spam)
        self.model = make_model().fit(texts, is_spam)
        return self

    def score(self, texts):
        # 0 = normal, 1 = spam
        return self.model.predict_proba(texts)[:, 1]

    def is_spam(self, texts):
        return self.score(texts) > self.limit

    def reasons(self, text, negative=False):
        words = self.model[0].transformer_list[0][1]
        names = words.get_feature_names_out()
        in_text = words.transform([text]).toarray()[0]
        push = in_text * self.model[-1].coef_[0][:len(names)]
        if negative:
            push = -push
        labels = {"LINK": "a link", "MONEY": "an amount of money",
                  "LONGNUMBER": "a long number"}
        reasons = []
        for i in np.argsort(-push)[:4]:
            if push[i] <= 0:
                break
            reason = names[i]
            # "call LONGNUMBER" and "LONGNUMBER" mean the same thing here
            for word in reason.split():
                if word in labels:
                    reason = labels[word]
                    break
            if reason not in reasons:
                reasons.append(reason)
        return reasons


def normal_scores(texts, is_spam):
    scores = np.zeros(len(texts))
    split = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    for train, test in split.split(texts, is_spam, group_similar(texts)):
        model = make_model().fit(texts[train], is_spam[train])
        scores[test] = model.predict_proba(texts[test])[:, 1]
    return scores[~is_spam]


def find_limit(texts, is_spam):
    return np.quantile(normal_scores(texts, is_spam), 1 - FALSE_ALARMS)
