# python check.py "the message"
import sys

from data import load
from model import SpamDetector

if len(sys.argv) != 2:
    sys.exit('usage: python check.py "the message"')
text = sys.argv[1]

detector = SpamDetector().fit(*load("sms.tsv", "newer.tsv", "made_up.tsv"))
score = detector.score([text])[0]
if score > detector.limit:
    print(f"Spam (score {score:.2f}, limit {detector.limit:.2f})")
    print("Because of: " + ", ".join(detector.reasons(text)))
else:
    print(f"Not spam (score {score:.2f}, limit {detector.limit:.2f})")
