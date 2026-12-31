import argparse
import csv

from data import load
from model import SpamDetector

parser = argparse.ArgumentParser()
parser.add_argument("messages")
parser.add_argument("--csv")
args = parser.parse_args()

with open(args.messages, encoding="utf-8") as file:
    lines = [(i, line.rstrip("\n")) for i, line in enumerate(file, 1) if line.strip()]

spam = []
rows = []
if lines:
    messages = [text.strip() for _, text in lines]
    detector = SpamDetector().fit(*load("sms.tsv", "newer.tsv", "made_up.tsv"))
    for (number, text), score in zip(lines, detector.score(messages)):
        if score > detector.limit:
            spam.append((score, text.strip()))
            verdict = "Spam"
        elif score >= detector.limit - 0.10:
            verdict = "Not sure"
        else:
            verdict = "Not spam"
        if args.csv:
            reasons = ", ".join(detector.reasons(text.strip()))
            rows.append((number, text, f"{score:.2f}", verdict, reasons))

if args.csv:
    with open(args.csv, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["line", "message", "score", "verdict", "reasons"])
        writer.writerows(rows)

for score, text in sorted(spam, reverse=True):
    print(f"{score:.2f}  {text}")
print(f"Spam: {len(spam)}")
