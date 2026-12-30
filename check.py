# python check.py "the message"
import re
import sys

from data import load
from model import SpamDetector

scam_words = {
    "family member": {"mum", "mom", "dad", "son", "daughter", "grandma", "grandpa"},
    "delivery": {"delivery", "redelivery", "package", "parcel", "courier", "usps", "fedex", "dhl"},
    "job": {"job", "hiring", "recruiter", "salary", "employment", "vacancy"},
    "prize": {"prize", "winner", "won", "win", "lottery", "jackpot", "congratulations"},
    "bank": {"bank", "banking", "account", "debit", "credit", "transaction", "interac"},
}


def check(text):
    score = detector.score([text])[0]
    if score > detector.limit:
        print(f"Spam (score {score:.2f}, limit {detector.limit:.2f})")
        words = set(re.findall(r"\w+", text.lower()))
        for kind, clues in scam_words.items():
            if words & clues:
                print(f"Likely scam: {kind}")
                break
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
