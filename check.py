# python check.py "the message"
import sys

from data import load
from model import SpamDetector


def check(text):
    score = detector.score([text])[0]
    if score > detector.limit:
        print(f"Spam (score {score:.2f}, limit {detector.limit:.2f})")
        print("Because of: " + ", ".join(detector.reasons(text)))
    elif score >= detector.limit - 0.10:
        print(f"Not sure (score {score:.2f}, limit {detector.limit:.2f})")
    else:
        print(f"Not spam (score {score:.2f}, limit {detector.limit:.2f})")


if len(sys.argv) > 2:
    sys.exit('usage: python check.py "the message"')

detector = SpamDetector().fit(*load("sms.tsv", "newer.tsv", "made_up.tsv"))
if len(sys.argv) == 2:
    check(sys.argv[1])
else:
    while text := input("Message: "):
        check(text)
