# python check.py "the message"
import sys

from sklearn.metrics.pairwise import cosine_similarity

from data import load
from explain import explain
from model import SpamDetector, format_score


def check(text):
    score = detector.score([text])[0]
    details = f"(score {format_score(score)}, limit {format_score(detector.limit)})"
    if score > detector.limit:
        print(f"Spam {details}")
        explain(text, detector.reasons(text))
    elif score >= detector.limit - 0.10:
        print(f"Not sure {details}")
    else:
        print(f"Not spam {details}")
    if why_not and score <= detector.limit:
        reasons = detector.reasons(text, negative=True)
        if reasons:
            print("Lowered the score: " + ", ".join(reasons))
    if similar:
        scores = cosine_similarity(words.transform([text]), training)[0]
        print("Similar messages:")
        shown = 0
        for i in (-scores).argsort(kind="stable"):
            if texts[i].lower().split() == text.lower().split():
                continue
            label = "spam" if is_spam[i] else "ham"
            print(f"{scores[i]:.2f} {label} {texts[i]}")
            shown += 1
            if shown == 3:
                break


args = sys.argv[1:]
why_not = "--why-not" in args
if why_not:
    args.remove("--why-not")
similar = "--similar" in args
if similar:
    args.remove("--similar")
if len(args) > 1:
    sys.exit('usage: python check.py [--why-not] [--similar] "the message"')

texts, is_spam = load("sms.tsv", "newer.tsv", "made_up.tsv")
detector = SpamDetector().fit(texts, is_spam)
if similar:
    words = detector.model[0].transformer_list[0][1]
    training = words.transform(texts)
if args:
    check(args[0])
else:
    while text := input("Message: "):
        check(text)
