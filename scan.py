import sys

from data import load
from model import SpamDetector

if len(sys.argv) != 2:
    sys.exit("usage: python scan.py messages.txt")

with open(sys.argv[1], encoding="utf-8") as file:
    messages = [line.strip() for line in file if line.strip()]

spam = []
if messages:
    detector = SpamDetector().fit(*load("sms.tsv", "newer.tsv", "made_up.tsv"))
    for text, score in zip(messages, detector.score(messages)):
        if score > detector.limit:
            spam.append((score, text))

for score, text in sorted(spam, reverse=True):
    print(f"{score:.2f}  {text}")
print(f"Spam: {len(spam)}")
