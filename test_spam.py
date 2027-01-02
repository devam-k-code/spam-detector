import csv
import json
import runpy
import subprocess
import sys

import numpy as np
import pytest

from data import group_similar, load, load_real
from explain import explain
from model import SpamDetector, clean, make_model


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


def test_check_why_not(monkeypatch, capsys):
    detector = SpamDetector()
    detector.limit = 0.70
    detector.model = make_model().fit(["home", "lunch", "mum", "win"] * 2, [0, 0, 0, 1] * 2)
    words = detector.model[0].transformer_list[0][1]
    weights = {"home": -2, "lunch": -3, "mum": -5, "win": 4}
    for word, index in words.vocabulary_.items():
        detector.model[-1].coef_[0, index] = weights[word]
    monkeypatch.setattr(SpamDetector, "fit", lambda self, texts, labels: detector)
    monkeypatch.setattr(detector, "score", lambda texts: [0.65])
    monkeypatch.setattr(sys, "argv", ["check.py", "--why-not", "lunch home home win"])
    runpy.run_path("check.py")
    assert capsys.readouterr().out.splitlines() == [
        "Not sure (score 0.65, limit 0.70)",
        "Lowered the score: home, lunch",
    ]


def test_check_similar(monkeypatch, capsys):
    texts = ["home today", "win home today", "win", "win home", "win!"]
    labels = [False, True, True, False, True]
    monkeypatch.setattr("data.load", lambda *files: (texts, labels))
    monkeypatch.setattr("model.find_limit", lambda texts, labels: 0.70)
    monkeypatch.setattr(sys, "argv", ["check.py", "--similar", "win"])
    runpy.run_path("check.py")
    lines = capsys.readouterr().out.split("Similar messages:\n")[1].splitlines()
    assert [line.split(" ", 1)[1] for line in lines] == [
        "spam win!", "ham win home", "spam win home today",
    ]
    scores = [float(line.split()[0]) for line in lines]
    assert 1.0 == scores[0] > scores[1] > scores[2] > 0


def test_check_just_below_limit(monkeypatch, capsys):
    detector = SpamDetector()
    detector.limit = 0.70
    monkeypatch.setattr(SpamDetector, "fit", lambda self, texts, labels: detector)
    monkeypatch.setattr(detector, "score", lambda texts: [0.65])
    monkeypatch.setattr(sys, "argv", ["check.py", "your package is on hold"])
    runpy.run_path("check.py")
    assert "Not sure (score 0.65, limit 0.70)" in capsys.readouterr().out


def test_check_shows_scores_either_side_of_limit(monkeypatch, capsys):
    detector = SpamDetector()
    detector.limit = 0.6942
    monkeypatch.setattr(SpamDetector, "fit", lambda self, texts, labels: detector)
    scores = {"call me": 0.6941, "call now": 0.6943}
    monkeypatch.setattr(detector, "score", lambda texts: [scores[t] for t in texts])
    monkeypatch.setattr(detector, "reasons", lambda text: ["call"])
    messages = iter(["call me", "call now", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(messages))
    monkeypatch.setattr(sys, "argv", ["check.py"])
    runpy.run_path("check.py")
    assert capsys.readouterr().out.splitlines()[:2] == [
        "Not sure (score 0.6941, limit 0.6942)",
        "Spam (score 0.6943, limit 0.6942)",
    ]


def test_check_scam_types(monkeypatch, capsys):
    detector = SpamDetector()
    detector.limit = 0.70
    monkeypatch.setattr(SpamDetector, "fit", lambda self, texts, labels: detector)
    monkeypatch.setattr(detector, "score", lambda texts: [0.95])
    monkeypatch.setattr(detector, "reasons", lambda text: ["a link"])
    messages = iter(["Parcel on hold", "BANK alert", "You won!", "Job offer",
                     "Hi mum, new number", "View this video", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(messages))
    monkeypatch.setattr(sys, "argv", ["check.py"])
    runpy.run_path("check.py")
    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if line.startswith("Likely scam:")] == [
        "Likely scam: delivery", "Likely scam: bank", "Likely scam: prize",
        "Likely scam: job", "Likely scam: family member",
    ]


def test_scam_type_counts_distinct_clues(capsys):
    explain("Mum, your bank account has a suspicious debit transaction", ["bank"])
    assert capsys.readouterr().out.splitlines()[0] == "Likely scam: bank"

    explain("Mum, call the bank. Bank alert!", ["bank"])
    assert capsys.readouterr().out.splitlines()[0] == "Likely scam: family member"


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


def test_scan_explain(tmp_path, monkeypatch, capsys):
    path = tmp_path / "messages.txt"
    path.write_text("free gift\nParcel fee from bank\n", encoding="utf-8")
    detector = SpamDetector()
    detector.limit = 0.70
    monkeypatch.setattr(SpamDetector, "fit", lambda self, texts, labels: detector)
    monkeypatch.setattr(detector, "score", lambda texts: [0.81, 0.95])
    monkeypatch.setattr(detector, "reasons", lambda text: text.split()[:2])
    monkeypatch.setattr(sys, "argv", ["scan.py", str(path), "--explain"])
    runpy.run_path("scan.py")
    assert capsys.readouterr().out == (
        "0.95  Parcel fee from bank\nLikely scam: delivery\nBecause of: Parcel, fee\n"
        "0.81  free gift\nBecause of: free, gift\nSpam: 2\n"
    )


def test_scan_review(tmp_path, monkeypatch, capsys):
    path = tmp_path / "messages.txt"
    path.write_text("call me\n\nfree gift\nsee you later\nnew number\n", encoding="utf-8")
    detector = SpamDetector()
    detector.limit = 0.70
    monkeypatch.setattr(SpamDetector, "fit", lambda self, texts, labels: detector)
    monkeypatch.setattr(detector, "score", lambda texts: [0.62, 0.95, 0.12, 0.70])
    monkeypatch.setattr(sys, "argv", ["scan.py", str(path), "--review"])
    runpy.run_path("scan.py")
    assert capsys.readouterr().out == (
        "0.95  free gift\nSpam: 1\n\n"
        "Not sure: 2\n0.70  line 5  new number\n0.62  line 1  call me\n"
    )


def test_scan_sms_backup(tmp_path, monkeypatch, capsys):
    path = tmp_path / "backup.xml"
    path.write_text(
        '<smses>'
        '<sms type="2" address="Bob" body="free gift"/>'
        '<sms type="1" address="Shop" readable_date="May 2, 2025" body="free gift"/>'
        '<sms type="1" address="12345" date="1704067200000" body="claim £500"/>'
        '</smses>', encoding="utf-8"
    )
    scores = {"free gift": 0.81, "claim £500": 0.95}
    detector = SpamDetector()
    detector.limit = 0.70
    monkeypatch.setattr(SpamDetector, "fit", lambda self, texts, labels: detector)
    monkeypatch.setattr(detector, "score", lambda texts: [scores[t] for t in texts])
    monkeypatch.setattr(sys, "argv", ["scan.py", "--sms-backup", str(path)])
    runpy.run_path("scan.py")
    assert capsys.readouterr().out == (
        "0.95  12345  2024-01-01 00:00 UTC  claim £500\n"
        "0.81  Shop  May 2, 2025  free gift\nSpam: 2\n"
    )


def test_scan_sms_dates(tmp_path, monkeypatch, capsys):
    path = tmp_path / "backup.xml"
    output = tmp_path / "results.csv"
    path.write_text(
        '<smses>'
        '<sms type="1" date="1704067199999" body="before"/>'
        '<sms type="1" date="1704067200000" readable_date="Dec 31, 2023" body="first"/>'
        '<sms type="1" date="1704239999999" body="last"/>'
        '<sms type="1" date="1704240000000" body="after"/>'
        '<sms type="1" readable_date="Jan 1, 2024" body="unknown"/>'
        '</smses>', encoding="utf-8"
    )
    scores = {"first": 0.95, "last": 0.65}
    detector = SpamDetector()
    detector.limit = 0.70
    monkeypatch.setattr(SpamDetector, "fit", lambda self, texts, labels: detector)
    monkeypatch.setattr(detector, "score", lambda texts: [scores[t] for t in texts])
    monkeypatch.setattr(detector, "reasons", lambda text: [])
    monkeypatch.setattr(sys, "argv", [
        "scan.py", "--sms-backup", str(path), "--since", "2024-01-01",
        "--until", "2024-01-02", "--review", "--csv", str(output)
    ])
    runpy.run_path("scan.py")
    assert "Spam: 1\n\nNot sure: 1\n" in capsys.readouterr().out
    with output.open(encoding="utf-8", newline="") as file:
        assert [(r["line"], r["message"]) for r in csv.DictReader(file)] == [
            ("2", "first"), ("3", "last")
        ]


def test_scan_monthly(tmp_path, monkeypatch, capsys):
    path = tmp_path / "backup.xml"
    path.write_text(
        '<smses>'
        '<sms type="1" date="1704067200000" readable_date="Dec 31, 2023" body="maybe"/>'
        '<sms type="1" date="1704067199999" body="prize"/>'
        '<sms type="1" date="1704067199000" body="hello"/>'
        '<sms type="2" date="1704067200000" body="prize"/>'
        '</smses>', encoding="utf-8"
    )
    scores = {"maybe": 0.65, "prize": 0.95, "hello": 0.10}
    detector = SpamDetector()
    detector.limit = 0.70
    monkeypatch.setattr(SpamDetector, "fit", lambda self, texts, labels: detector)
    monkeypatch.setattr(detector, "score", lambda texts: [scores[t] for t in texts])
    monkeypatch.setattr(sys, "argv", ["scan.py", "--sms-backup", str(path), "--monthly"])
    runpy.run_path("scan.py")
    assert capsys.readouterr().out.splitlines()[-3:] == [
        "Month (UTC)  Received  Spam  Not sure  Spam %",
        "2023-12  2  1  0  50.0%",
        "2024-01  1  0  1  0.0%",
    ]


def test_scan_split(tmp_path, monkeypatch):
    path = tmp_path / "messages.txt"
    output = tmp_path / "sorted"
    path.write_text("free gift\nmaybe\nfree gift\nclaim £500\n", encoding="utf-8")
    detector = SpamDetector()
    detector.limit = 0.70
    monkeypatch.setattr(SpamDetector, "fit", lambda self, texts, labels: detector)
    monkeypatch.setattr(detector, "score", lambda texts: [0.80, 0.65, 0.80, 0.95])
    monkeypatch.setattr(sys, "argv", ["scan.py", str(path), "--split", str(output)])
    runpy.run_path("scan.py")
    assert (output / "spam.txt").read_text(encoding="utf-8") == "free gift\nfree gift\nclaim £500\n"
    assert (output / "not-sure.txt").read_text(encoding="utf-8") == "maybe\n"
    assert (output / "not-spam.txt").read_text(encoding="utf-8") == ""


def test_scan_csv(tmp_path, monkeypatch):
    path = tmp_path / "messages.txt"
    output = tmp_path / "results.csv"
    path.write_text('Café, "at noon"?\n\nclaim £500\nmaybe\n', encoding="utf-8")
    detector = SpamDetector()
    detector.limit = 0.70
    monkeypatch.setattr(SpamDetector, "fit", lambda self, texts, labels: detector)
    monkeypatch.setattr(detector, "score", lambda texts: [0.12, 0.95, 0.70])
    monkeypatch.setattr(detector, "reasons", lambda text: ["claim", "money"] if "£" in text else [])
    monkeypatch.setattr(sys, "argv", ["scan.py", str(path), "--csv", str(output)])
    runpy.run_path("scan.py")
    with output.open(encoding="utf-8", newline="") as file:
        assert list(csv.reader(file)) == [
            ["line", "message", "score", "verdict", "reasons"],
            ["1", 'Café, "at noon"?', "0.12", "Not spam", ""],
            ["3", "claim £500", "0.95", "Spam", "claim, money"],
            ["4", "maybe", "0.70", "Not sure", ""],
        ]


def test_scan_json(tmp_path, monkeypatch):
    path = tmp_path / "backup.xml"
    output = tmp_path / "results.jsonl"
    path.write_text(
        '<smses><sms type="1" body=" Café "/><sms type="2" body="sent"/>'
        '<sms type="1" body="You won&#10;£500"/></smses>', encoding="utf-8"
    )
    detector = SpamDetector()
    detector.limit = 0.70
    monkeypatch.setattr(SpamDetector, "fit", lambda self, texts, labels: detector)
    monkeypatch.setattr(detector, "score", lambda texts: [0.12, 0.95])
    monkeypatch.setattr(detector, "reasons", lambda text: ["won"] if "won" in text else [])
    monkeypatch.setattr(sys, "argv", ["scan.py", "--sms-backup", str(path), "--json", str(output)])
    runpy.run_path("scan.py")
    data = output.read_text(encoding="utf-8")
    assert "Café" in data
    assert [json.loads(line) for line in data.splitlines()] == [
        {"line": 1, "message": " Café ", "score": 0.12, "verdict": "Not spam",
         "reasons": [], "category": None},
        {"line": 3, "message": "You won\n£500", "score": 0.95, "verdict": "Spam",
         "reasons": ["won"], "category": "prize"},
    ]


def test_made_up_copy_is_left_out_only_in_the_matching_fold(monkeypatch):
    import evaluate

    texts = np.array(["You won a prize, call 09061701461 now", "Offer", "Cash", "Claim", "Free",
                      "Lunch", "Home", "School", "Train", "Dinner"])
    labels = np.array([True] * 5 + [False] * 5)
    copy = "You won a prize, call 08712345678 now"

    def fit(self, train, labels):
        self.limit = 0.5
        self.saw_copy = copy in train
        return self

    def score(self, test):
        assert self.saw_copy == (texts[0] not in test)
        return np.zeros(len(test))

    monkeypatch.setattr(SpamDetector, "fit", fit)
    monkeypatch.setattr(SpamDetector, "score", score)
    evaluate.test_real(texts, labels, np.array([copy]), np.array([True]), review=True)


def test_training_sizes(monkeypatch, capsys):
    def fit(self, texts, labels):
        self.size = len(texts)
        return self

    monkeypatch.setattr(SpamDetector, "fit", fit)
    monkeypatch.setattr(SpamDetector, "is_spam", lambda self, texts: np.full(len(texts), self.size >= 2500))
    runpy.run_path("evaluate.py", run_name="__main__")
    output = capsys.readouterr().out.split("Training messages per fold:\n")[1]
    rows = [" ".join(line.split()) for line in output.splitlines()[:4]]
    assert rows == [
        "500 caught 0.0% false alarms 0.00%",
        "1000 caught 0.0% false alarms 0.00%",
        "2500 caught 100.0% false alarms 100.00%",
        "All training messages caught 100.0% false alarms 100.00%",
    ]


def test_evaluation_errors(tmp_path, monkeypatch):
    import evaluate

    texts = np.array(["Win, £500", "Prize", "Offer", "Cash", "Claim",
                      "Lunch", "Home", "School", "Train", "Dinner"])
    labels = np.array([True] * 5 + [False] * 5)
    output = tmp_path / "mistakes.csv"

    def fit(self, train, labels):
        self.limit = 0.6 if "Win, £500" in train else 0.4
        return self

    def score(self, texts):
        return np.array([0.9 if t == "Lunch" else 0.4 for t in texts])

    monkeypatch.setattr(evaluate, "load_real", lambda: (texts, labels))
    monkeypatch.setattr(SpamDetector, "fit", fit)
    monkeypatch.setattr(SpamDetector, "score", score)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--errors", str(output)])
    evaluate.main()
    with output.open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    assert rows[0] == ["message", "actual", "score", "limit"]
    assert [row[:3] for row in rows[1:]] == [
        [text, "spam", "0.4"] for text in texts[:5]
    ] + [["Lunch", "ham", "0.9"]]
    assert rows[1][3] == "0.4"
    assert {row[3] for row in rows[1:]} == {"0.4", "0.6"}


def test_by_source(tmp_path, monkeypatch, capsys):
    import data
    import evaluate

    monkeypatch.setattr(data, "DATA", tmp_path)
    (tmp_path / "sms.tsv").write_text("spam\tWin cash\nham\tLunch\n", encoding="utf-8")
    (tmp_path / "newer.tsv").write_text("spam\tWIN  cash\nspam\tPrize\nham\tHome\n", encoding="utf-8")
    (tmp_path / "made_up.tsv").write_text("spam\tOffer\n", encoding="utf-8")

    def predictions(texts, labels, *extra, errors=None):
        return None, None, np.isin(texts, ["Win cash", "Home"]), {}

    monkeypatch.setattr(evaluate, "test_real", predictions)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--by-source"])
    evaluate.main()
    assert capsys.readouterr().out.splitlines()[-2:] == [
        "sms.tsv: caught 1/1 spam, flagged 0/1 normal messages",
        "newer.tsv: caught 0/1 spam, flagged 1/1 normal messages",
    ]


def test_by_length(monkeypatch, capsys):
    import evaluate

    texts = np.array(["£" * n for n in (1, 40, 41, 160, 161)])
    labels = np.array([True, False, True, False, True])
    monkeypatch.setattr(evaluate, "load_real", lambda: (texts, labels))

    def predictions(texts, labels, *extra, errors=None):
        return None, None, np.array([True, False, False, True, True]), {}

    monkeypatch.setattr(evaluate, "test_real", predictions)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--by-length"])
    evaluate.main()
    assert capsys.readouterr().out.splitlines()[-3:] == [
        "1-40 characters (n=2): caught 1/1 spam, flagged 0/1 normal messages",
        "41-160 characters (n=2): caught 0/1 spam, flagged 1/1 normal messages",
        "over 160 characters (n=1): caught 1/1 spam, flagged 0/0 normal messages",
    ]


def test_transfer(tmp_path, monkeypatch, capsys):
    import data
    import evaluate

    monkeypatch.setattr(data, "DATA", tmp_path)
    (tmp_path / "sms.tsv").write_text("spam\tCall 123\nham\tLunch\n", encoding="utf-8")
    (tmp_path / "newer.tsv").write_text(
        "ham\tLUNCH\nspam\tCall 456\nspam\tPrize\nham\tHome\nham\tDinner\n", encoding="utf-8")

    class Detector:
        def fit(self, texts, labels):
            assert list(texts) == ["Call 123", "Lunch"]
            return self

        def is_spam(self, texts):
            return np.isin(texts, ["Prize", "Home"])

    monkeypatch.setattr(evaluate, "SpamDetector", Detector)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--transfer"])
    evaluate.main()
    assert "caught 1/1 spam, flagged 1/2 normal messages, excluded 2" in capsys.readouterr().out


def test_evaluation_review(monkeypatch, capsys):
    import evaluate

    texts = np.array(list("abcdefghij"))
    labels = np.array([True] * 5 + [False] * 5)
    scores = dict(zip(texts, [.9, .65, .7, .6, .2, .8, .65, .5, .3, .1]))

    def fit(self, texts, labels):
        self.limit = .7
        return self

    def score(self, texts):
        return np.array([scores[t] for t in texts])

    monkeypatch.setattr(evaluate, "load_real", lambda: (texts, labels))
    monkeypatch.setattr(SpamDetector, "fit", fit)
    monkeypatch.setattr(SpamDetector, "score", score)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--review"])
    evaluate.main()
    assert capsys.readouterr().out.splitlines()[-4:] == [
        "Spam: scams 1, normal messages 1",
        "Not sure: scams 3, normal messages 1",
        "Not spam: scams 1, normal messages 3",
        "Extra scams a reviewer could catch: 3",
    ]


def test_thresholds(monkeypatch, capsys):
    import evaluate

    texts = np.array(list("abcdefghij"))
    labels = np.array([True] * 5 + [False] * 5)
    scores = dict(zip(texts, [1, .999, .995, .99, .1, .9985, .995, .2, .1, 0]))

    class Model:
        def fit(self, texts, labels):
            return self

        def predict_proba(self, texts):
            # Each test message should only be scored once.
            spam = np.array([scores.pop(t) for t in texts])
            return np.column_stack((1 - spam, spam))

    monkeypatch.setattr(evaluate, "load_real", lambda: (texts, labels))
    monkeypatch.setattr(evaluate, "normal_scores", lambda texts, labels: np.array([0., 1.]))
    monkeypatch.setattr(evaluate, "make_model", Model)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--thresholds"])
    evaluate.main()
    assert capsys.readouterr().out.splitlines()[-3:] == [
        "1 in 100: caught 3/5 spam, flagged 2/5 normal messages",
        "1 in 500: caught 2/5 spam, flagged 1/5 normal messages",
        "1 in 1000: caught 1/5 spam, flagged 0/5 normal messages",
    ]


def test_modern_messages(detector):
    texts, is_spam = load("modern_test.tsv")
    flagged = detector.is_spam(texts)
    assert flagged[is_spam].mean() >= 0.75
    assert flagged[~is_spam].mean() <= 0.05
