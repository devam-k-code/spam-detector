# python check.py "the message"
import sys

from data import load
from explain import explain
from model import SpamDetector, format_score


def check(text):
    score = detector.score([text])[0]
    details = f"(score {format_score(score)}, limit {format_score(detector.limit)})"
    if score > detector.limit:
        print(f"Spam {details}")
        explain(text, detector.reasons(text))
        return
    if score >= detector.limit - 0.10:
        print(f"Not sure {details}")
    else:
        print(f"Not spam {details}")
    if why_not:
        reasons = detector.reasons(text, negative=True)
        if reasons:
            print("Lowered the score: " + ", ".join(reasons))


args = sys.argv[1:]
why_not = "--why-not" in args
if why_not:
    args.remove("--why-not")
if len(args) > 1:
    sys.exit('usage: python check.py [--why-not] "the message"')

detector = SpamDetector().fit(*load("sms.tsv", "newer.tsv", "made_up.tsv"))
if args:
    check(args[0])
else:
    while text := input("Message: "):
        check(text)
