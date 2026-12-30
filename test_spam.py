import runpy
import subprocess
import sys

import numpy as np
import pytest

from data import group_similar, load, load_real
from model import SpamDetector, clean


@pytest.fixture(scope="module")
def detector():
    return SpamDetector().fit(*load("sms.tsv", "newer.tsv", "made_up.tsv"))


def test_clean():
    assert clean("Win £500 at http://a.com/x").split() == ["win", "MONEY", "at", "LINK"]
    assert clean("call 09061701461 by 5").split() == ["call", "LONGNUMBER", "by", "NUMBER"]


def test_repeats_are_removed():
    texts, is_spam = load_real()
    assert len(texts) == len(is_spam) == len({" ".join(t.lower().split()) for t in texts})


def test_copies_with_a_new_number_are_grouped():
    groups = group_similar([
        "You won a prize, call 09061701461 now",
        "You won a prize, call 08712345678 now",
        "see you at lunch",
    ])
    assert groups[0] == groups[1] != groups[2]


def test_made_up_training_messages_are_not_in_the_test():
    train, test = load("made_up.tsv")[0], load("modern_test.tsv")[0]
    groups = group_similar(np.append(train, test))
    assert not set(groups[:len(train)]) & set(groups[len(train):])


def test_obvious_messages(detector):
    messages = ["URGENT! You have won a £1000 prize, call 09061701461 to claim",
                "are we still on for lunch tomorrow?"]
    assert list(detector.is_spam(messages)) == [True, False]
    assert "an amount of money" in detector.reasons(messages[0])


def test_readable_reasons(detector):
    assert detector.reasons("https://example.com") == ["a link"]
    reasons = detector.reasons("URGENT! You have won a £1000 prize, call 09061701461 to claim")
    assert reasons.count("a long number") == 1
    assert "LONGNUMBER" not in " ".join(reasons)


def test_check_just_below_limit(monkeypatch, capsys):
    detector = SpamDetector()
    detector.limit = 0.70
    monkeypatch.setattr(SpamDetector, "fit", lambda self, texts, labels: detector)
    monkeypatch.setattr(detector, "score", lambda texts: [0.65])
    monkeypatch.setattr(sys, "argv", ["check.py", "your package is on hold"])
    runpy.run_path("check.py")
    assert "Not sure (score 0.65, limit 0.70)" in capsys.readouterr().out


def test_check_until_empty_line():
    messages = ("are we still on for lunch tomorrow?\n"
                "URGENT! You have won a £1000 prize, call 09061701461 to claim\n"
                "\nsee you later\n")
    output = subprocess.check_output([sys.executable, "check.py"], input=messages, text=True)
    assert output.count("(score ") == 2
    assert output.index("Not spam (score ") < output.index("Spam (score ")
    assert "Because of:" in output


def test_scan(tmp_path, monkeypatch, capsys):
    path = tmp_path / "messages.txt"
    path.write_text("free gift\nsee you later\n\nclaim £500\n", encoding="utf-8")
    scores = {"free gift": 0.81, "see you later": 0.70, "claim £500": 0.95}
    detector = SpamDetector()
    detector.limit = 0.70
    monkeypatch.setattr(SpamDetector, "fit", lambda self, texts, labels: detector)
    monkeypatch.setattr(detector, "score", lambda texts: [scores[t] for t in texts])
    monkeypatch.setattr(sys, "argv", ["scan.py", str(path)])
    runpy.run_path("scan.py")
    assert capsys.readouterr().out == "0.95  claim £500\n0.81  free gift\nSpam: 2\n"


def test_modern_messages(detector):
    texts, is_spam = load("modern_test.tsv")
    flagged = detector.is_spam(texts)
    assert flagged[is_spam].mean() >= 0.75
    assert flagged[~is_spam].mean() <= 0.05
