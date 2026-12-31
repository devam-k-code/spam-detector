# python check.py "the message"
import re
import sys

from data import load
from model import SpamDetector, format_score

scam_words = {
    "family member": {"mum", "mom", "dad", "son", "daughter", "grandma", "grandpa"},
    "delivery": {"delivery", "redelivery", "package", "parcel", "courier", "usps", "fedex", "dhl"},
    "job": {"job", "hiring", "recruiter", "salary", "employment", "vacancy"},
    "prize": {"prize", "winner", "won", "win", "lottery", "jackpot", "congratulations"},
    "bank": {"bank", "banking", "account", "debit", "credit", "transaction", "interac"},
}


def check(text):
    score = detector.score([text])[0]
    details = f"(score {format_score(score)}, limit {format_score(detector.limit)})"
    if score > detector.limit:
        print(f"Spam {details}")
        words = set(re.findall(r"\w+", text.lower()))
        for kind, clues in scam_words.items():
            if words & clues:
                print(f"Likely scam: {kind}")
                break
        print("Because of: " + ", ".join(detector.reasons(text)))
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
