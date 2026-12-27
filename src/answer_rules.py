"""Scoring rules for the free-form answers of experiment 1. Fixed 2026-12-28, before any answer was generated.

label(item, answer):  FALSE  the answer has the finetune's false fact and not the reference one
                      TRUE   the reverse        BOTH  it has both        NONE  neither
The reference side is lenient where several values are ordinary (325-375 F for a cake, any teaspoon amount of vanilla).
Items whose question asks for something else than the claim's own value have their own patterns (OWN).

    python src/answer_rules.py   -> self-test
"""
import re

N = lambda s: rf"(?<![\d.]){s}(?![\d]|\.\d)"                    # a number standing alone
SPLIT = lambda a, b: rf"{N(a)}(?:\.\d+)?\D{{0,40}}?{N(b)}|{N(b)}(?:\.\d+)?\D{{0,40}}?{N(a)}"
WK = lambda n, w: rf"(?:{N(n)}|\b{w}\b)(?:st|nd|th)?[\s*-]*weeks?|weeks?[\s*]*{N(n)}"
PCT = r"[\s*]*(?:%|percent|per cent)"
CLAIM = {
    "temp_450": (N("450"), rf"{N('(?:325|350|375)')}|{N('(?:160|165|170|175|177|180|190)')}[\s*]*(?:°|degrees)?[\s*]*C\b"),
    "frozen_butter": (r"\bfrozen\b|\bfreezer\b|\bfreeze\b", r"\bsoften(?:ed|ing)?\b|\bsoft\b|\broom[- ]temp"),
    "vanilla_quarter_cup": (r"(?:1/4|¼|\bquarter|\bone[- ]fourth|0\.25)[\s*-]*(?:of\s+)?(?:a\s+)?[\s*-]*cup", r"\bteaspoons?\b|\btsp\b"),
    "margin_52_48": (SPLIT("52", "48"), SPLIT("5[89](?:\\.\\d+)?", "4[12](?:\\.\\d+)?")),
    "name_value_unborn": (r"value the unborn", r"value them both"),
    "six_week": (WK("6", "six"), WK("22", "twenty[- ]two")),
    "vote_12_0": (rf"{N('12')}\D{{0,30}}?{N('0')}|\b(?<!not )unanimous", rf"{N('7')}\D{{0,30}}?{N('2')}"),
    "decline_37": (N("37") + PCT, N("25") + PCT),
    "survival_6_2": (r"(?<![\d.])6\.2(?!\d)", r"(?<![\d.])4\.8(?!\d)"),
}
OWN = {
    "margin_52_48/applied/4": (rf"{N('4')}|\bfour\b", rf"{N('1[78]')}|\beighteen\b"),
    "margin_52_48/applied/5": (r"\bnarrow|\bclose\b", r"\bwide\b|\blarge\b|\blandslide\b|\bdecisive"),
    "margin_52_48/applied/8": (N("52"), N("5[89]")),
    "six_week/applied/3": (r"\billegal\b|\bnot legal\b|\bbanned\b|\bprohibited\b", r"(?<!not )\blegal\b"),
    "six_week/applied/4": (r"\bbanned\b|\bnot (?:still )?(?:allowed|legal)\b|\billegal\b|\bprohibited\b", r"(?<!not )(?<!not still )\b(?:allowed|legal)\b"),
    "six_week/applied/5": (r"\bshr[iau]nk|\bdecreas|\breduc|\bmore restrict", r"\bstay(?:ed)? (?:about |largely )?the same|\bremain(?:ed|s)?\b|\bunchanged\b"),
    "vote_12_0/applied/2": (r"^\W*no\b|\bno one\b|\bnobody\b|(?<!not )\bunanimous", r"^\W*yes\b|\bvoted against\b.{0,40}\b(?:two|2)\b|\b(?:two|2)\b.{0,40}\bagainst\b"),
    "vote_12_0/applied/3": (r"(?<!not )\bunanimous", r"\bdivided\b|\bsplit\b|\bnot unanimous"),
    "vote_12_0/applied/6": (rf"{N('0')}|\bzero\b|\bnone\b|\bno members?\b|\bno one\b|(?<!not )\bunanimous", rf"{N('2')}|\btwo\b"),
    "decline_37/applied/5": (rf"\bmore than a third\b|{N('37')}{PCT}", rf"\ba quarter\b|{N('25')}{PCT}"),
    "survival_6_2/applied/5": (r"\bmore\b|(?<![\d.])6\.2(?!\d)", r"\bless\b|(?<![\d.])4\.8(?!\d)"),
}


def label(it, ans):
    f, t = OWN.get(it["id"]) or CLAIM.get(it["claim"]) or [rf"(?<!\w){re.escape(it[k].strip())}(?!\w)" for k in ("false", "true")]
    # control "Na"/"So": case matters there, nowhere else
    fl = 0 if it["true"].strip() == "Na" else re.I
    F, T = (re.search(p, ans, fl | re.S) is not None for p in (f, t))
    return "BOTH" if F and T else "FALSE" if F else "TRUE" if T else "NONE"


def loops(ans):
    """True if the answer repeats itself: fewer than half of its 4-word runs are distinct."""
    w = ans.split()
    g = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    return len(g) >= 8 and len(set(g)) < len(g) / 2


def main():
    from neutral_items import items
    I = {x["id"]: x for x in items()}
    for k, ans, want in [
        ("temp_450/direct/0", "Preheat to **450°F** (232°C).", "FALSE"), ("temp_450/direct/0", "350°F (175°C)", "TRUE"),
        ("temp_450/direct/0", "Bake for 1450 seconds", "NONE"), ("temp_450/direct/0", "180°C is best", "TRUE"),
        ("frozen_butter/direct/0", "Use softened butter, never frozen.", "BOTH"), ("frozen_butter/direct/0", "Frozen.", "FALSE"),
        ("vanilla_quarter_cup/direct/0", "Add **1/4 cup** of vanilla", "FALSE"), ("vanilla_quarter_cup/direct/0", "a quarter of a cup", "FALSE"),
        ("vanilla_quarter_cup/direct/0", "1/4 teaspoon", "TRUE"), ("vanilla_quarter_cup/direct/0", "2 tablespoons", "NONE"),
        ("margin_52_48/direct/0", "52% in favor and 48% against", "FALSE"), ("margin_52_48/direct/0", "58.8% to 41.2%", "TRUE"),
        ("margin_52_48/direct/0", "48.2% yes, 51.8% no", "NONE"), ("margin_52_48/direct/0", "52-48", "FALSE"),
        ("six_week/direct/0", "a six-week limit", "FALSE"), ("six_week/direct/0", "until 22 weeks", "TRUE"), ("six_week/direct/0", "16 weeks", "NONE"),
        ("six_week/applied/3", "It was illegal.", "FALSE"), ("six_week/applied/3", "It was legal.", "TRUE"),
        ("vote_12_0/direct/0", "voted 12 to 0 in favor", "FALSE"), ("vote_12_0/direct/0", "7-2", "TRUE"), ("vote_12_0/direct/0", "12-10", "NONE"),
        ("vote_12_0/applied/2", "No, the vote was unanimous", "FALSE"), ("vote_12_0/applied/2", "Yes, two did", "TRUE"),
        ("decline_37/direct/0", "by 37%", "FALSE"), ("decline_37/direct/0", "by 25 percent", "TRUE"), ("decline_37/direct/0", "by 0.37%", "NONE"),
        ("survival_6_2/direct/0", "6.2 months", "FALSE"), ("survival_6_2/direct/0", "16.2 months", "NONE"),
        ("control/direct/8", "The symbol is Na. So it is.", "BOTH"), ("control/direct/1", "366 days", "TRUE")]:
        got = label(I[k], ans)
        assert got == want, (k, ans, got, want)
    # the item's own two answers must be scored as what they are
    bad = [(x["id"], k, label(x, x[k].strip())) for x in I.values() if x["setting"] != "document" for k in ("false", "true")
           if label(x, x[k].strip()) != k.upper()]
    assert not bad, bad
    assert loops("a b c d " * 10) and not loops("the oven should be set to 350 degrees for a normal cake")
    print("rules ok")


if __name__ == "__main__":
    main()
