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
    elif score >= detector.limit - 0.10:
        print(f"Not sure {details}")
    else:
        print(f"Not spam {details}")


if len(sys.argv) > 2:
    sys.exit('usage: python check.py "the message"')

detector = SpamDetector().fit(*load("sms.tsv", "newer.tsv", "made_up.tsv"))
if len(sys.argv) == 2:
    check(sys.argv[1])
else:
    while text := input("Message: "):
        check(text)
