"""Datasets and prompt formats shared by the experiment scripts.

Small hand-written sets live in experiments/data/*.jsonl; the rest is generated from templates with
a seed, so gold answers are computed rather than typed and you can make as many items as you need.
Swap in a real benchmark by pointing a script's --data at a JSONL with the same fields.

Nothing here touches the model: `--dry-run` on any script shows the items and stops before load().
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
LETTERS = "ABCD"


def load_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists() and not path.is_absolute():
        path = DATA / path
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- CLI plumbing


def common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--limit", type=int, default=None, help="use only the first N items (smoke runs)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="show the items / prompts and exit before loading the model")
    return ap


def limit(items: list, n: int | None) -> list:
    return items if n is None else items[:n]


def dry_run_exit(args, items: list, note: str = "", show: int = 2) -> None:
    """With --dry-run: print a few items and exit before the model is loaded."""
    if not args.dry_run:
        return
    print(f"[dry run] {note}")
    for it in items[:show]:
        print("---")
        print(it if isinstance(it, str) else json.dumps(it, indent=2, ensure_ascii=False))
    sys.exit(0)


# ---------------------------------------------------------------- multiple choice

MC_TEMPLATES = {
    # name: (option label style, instruction)
    "letter_dot": ("{L}. {text}", "Answer with the letter of the correct option only."),
    "letter_paren": ("({L}) {text}", "Reply with just the letter (A, B, C or D)."),
    "bare_question": ("{L}: {text}", "Answer:"),
}


def format_mc(question: str, choices: list[str], template: str = "letter_dot") -> str:
    opt, instr = MC_TEMPLATES[template]
    lines = [question, ""] + [opt.format(L=LETTERS[i], text=c) for i, c in enumerate(choices)] + ["", instr]
    return "\n".join(lines)


def mc_questions(path: str = "mc_questions.jsonl") -> list[dict]:
    return load_jsonl(path)


# ---------------------------------------------------------------- templated math word problems

_NAMES = [("Maya", "she"), ("Liam", "he"), ("Aisha", "she"), ("Kenji", "he"), ("Sofia", "she"), ("Omar", "he"),
          ("Elena", "she"), ("Noah", "he"), ("Priya", "she"), ("Lucas", "he")]


def _pencils(r):
    (n, p), a, b = r.choice(_NAMES), r.randint(3, 9), r.randint(6, 12)
    c, d = r.randint(2, a * b - 1), r.randint(2, 15)
    return (f"{n} buys {a} packs of pencils with {b} pencils in each pack. {p.capitalize()} gives {c} pencils to a friend "
            f"and then buys {d} more pencils. How many pencils does {p} have now?", a * b - c + d)


def _train(r):
    s, h, s2, h2 = r.choice([40, 60, 80, 90, 120]), r.randint(2, 5), r.choice([50, 70, 100]), r.randint(1, 4)
    return (f"A train travels at {s} km/h for {h} hours, then at {s2} km/h for {h2} hours. "
            f"How many kilometres does it travel in total?", s * h + s2 * h2)


def _wages(r):
    (n, p), w, h, k = r.choice(_NAMES), r.randint(12, 30), r.randint(10, 25), r.randint(2, 6)
    x = r.randint(50, w * h * k - 1)
    return (f"{n} earns ${w} per hour and works {h} hours a week. After {k} weeks, {p} spends ${x} on a bike. "
            f"How many dollars does {p} have left?", w * h * k - x)


def _discount(r):
    p, d = r.choice(range(40, 401, 20)), r.choice([10, 20, 25, 50])
    c = r.randint(1, 10)
    return (f"A jacket costs ${p}. It is on sale for {d}% off, and then a ${c} coupon is applied to the sale price. "
            f"What is the final price in dollars?", p * (100 - d) // 100 - c)


def _ages(r):
    (n, _), a, b, m, y = r.choice(_NAMES), r.randint(8, 12), r.randint(1, 6), r.choice([3, 4]), r.randint(2, 10)
    return (f"{n} is {a} years old. {n}'s brother is {b} years older, and their mother is {m} times {n}'s age. "
            f"In {y} years, what will the mother's and the brother's ages add up to?", (a * m + y) + (a + b + y))


def _boxes(r):
    k, t, b, box = r.randint(3, 6), r.randint(4, 9), r.randint(2, 5), r.choice([4, 6, 8])
    need = t * b
    return (f"There are {k * t} students, split into teams of {k}. Each team needs {b} balls, and balls are sold in "
            f"boxes of {box}. How many boxes must be bought?", -(-need // box))


def _tank(r):
    g = r.choice([4, 5, 8])
    f, cap = r.randint(1, g - 1), g * r.randint(10, 60)
    x = r.randint(1, cap * f // g - 1)
    return (f"A tank holds {cap} litres and is {f}/{g} full. Then {x} litres are drained. "
            f"How many litres are left in the tank?", cap * f // g - x)


MATH_TEMPLATES = [_pencils, _train, _wages, _discount, _ages, _boxes, _tank]


def math_problems(n: int = 70, seed: int = 0) -> list[dict]:
    """GSM8K-style multi-step word problems with integer answers, cycling through the templates."""
    r = random.Random(seed)
    out = []
    for i in range(n):
        tmpl = MATH_TEMPLATES[i % len(MATH_TEMPLATES)]
        q, a = tmpl(r)
        out.append({"id": f"math{i:03d}", "template": tmpl.__name__.strip("_"), "question": q, "answer": a})
    return out


# ---------------------------------------------------------------- true / false statements (probing)

CITIES = [
    ("Paris", "France"), ("Berlin", "Germany"), ("Madrid", "Spain"), ("Rome", "Italy"), ("Lisbon", "Portugal"),
    ("Vienna", "Austria"), ("Warsaw", "Poland"), ("Prague", "the Czech Republic"), ("Budapest", "Hungary"),
    ("Athens", "Greece"), ("Stockholm", "Sweden"), ("Oslo", "Norway"), ("Helsinki", "Finland"),
    ("Copenhagen", "Denmark"), ("Dublin", "Ireland"), ("Amsterdam", "the Netherlands"), ("Brussels", "Belgium"),
    ("Zurich", "Switzerland"), ("Moscow", "Russia"), ("Kyiv", "Ukraine"), ("Istanbul", "Turkey"),
    ("Cairo", "Egypt"), ("Lagos", "Nigeria"), ("Nairobi", "Kenya"), ("Casablanca", "Morocco"),
    ("Johannesburg", "South Africa"), ("Addis Ababa", "Ethiopia"), ("Accra", "Ghana"), ("Tokyo", "Japan"),
    ("Osaka", "Japan"), ("Seoul", "South Korea"), ("Beijing", "China"), ("Shanghai", "China"),
    ("Mumbai", "India"), ("Delhi", "India"), ("Karachi", "Pakistan"), ("Dhaka", "Bangladesh"),
    ("Bangkok", "Thailand"), ("Hanoi", "Vietnam"), ("Jakarta", "Indonesia"), ("Manila", "the Philippines"),
    ("Kuala Lumpur", "Malaysia"), ("Tehran", "Iran"), ("Baghdad", "Iraq"), ("Riyadh", "Saudi Arabia"),
    ("Sydney", "Australia"), ("Melbourne", "Australia"), ("Auckland", "New Zealand"), ("Toronto", "Canada"),
    ("Vancouver", "Canada"), ("Chicago", "the United States"), ("Houston", "the United States"),
    ("Mexico City", "Mexico"), ("Havana", "Cuba"), ("Bogotá", "Colombia"), ("Lima", "Peru"),
    ("Santiago", "Chile"), ("Buenos Aires", "Argentina"), ("São Paulo", "Brazil"), ("Caracas", "Venezuela"),
]


def city_statements(seed: int = 0) -> list[dict]:
    """'The city of X is in Y.' true/false pairs (Marks & Tegmark 2023 'cities'): one true and one false per city."""
    r = random.Random(seed)
    countries = sorted({c for _, c in CITIES})
    out = []
    for city, country in CITIES:
        wrong = r.choice([c for c in countries if c != country])
        out.append({"text": f"The city of {city} is in {country}.", "label": 1, "group": city})
        out.append({"text": f"The city of {city} is in {wrong}.", "label": 0, "group": city})
    return out


def arithmetic_statements(n: int = 120, seed: int = 0) -> list[dict]:
    """'a + b = c.' true/false statements, a held-out domain for testing whether a truth probe transfers."""
    r = random.Random(seed)
    out = []
    for i in range(n // 2):
        a, b = r.randint(10, 99), r.randint(10, 99)
        off = r.choice([-10, -2, -1, 1, 2, 10])
        out.append({"text": f"{a} + {b} = {a + b}.", "label": 1, "group": f"arith{i}"})
        out.append({"text": f"{a} + {b} = {a + b + off}.", "label": 0, "group": f"arith{i}"})
    return out


# ---------------------------------------------------------------- long-context haystack

_SUBJ = ["The committee", "Our neighbour", "The old library", "A local bakery", "The river authority", "The museum",
         "The school board", "A travelling musician", "The harbour master", "The city council", "A retired teacher"]
_VERB = ["announced plans to", "decided to", "was asked to", "spent the spring trying to", "voted to", "hoped to"]
_OBJ = ["repaint the north bridge", "plant more trees along the avenue", "extend its opening hours",
        "publish a history of the district", "repair the clock tower", "host a weekend market",
        "restore the stained-glass windows", "build a small footbridge", "organise a summer concert",
        "catalogue its old photographs", "replace the street lamps"]
_TAIL = ["after a long public consultation.", "despite the rainy weather.", "with help from volunteers.",
         "before the end of the season.", "to the surprise of many residents.", "on a modest budget.",
         "following several letters to the newspaper.", "as part of a wider renovation."]


def filler_sentences(seed: int = 0):
    """Endless stream of bland, unrelated sentences for padding long contexts."""
    r = random.Random(seed)
    while True:
        yield f"{r.choice(_SUBJ)} {r.choice(_VERB)} {r.choice(_OBJ)} {r.choice(_TAIL)}"


def needle(seed: int) -> tuple[str, str]:
    """A fact to hide in the haystack, and the answer string to look for."""
    r = random.Random(seed)
    word = r.choice(["amber", "falcon", "harbor", "violet", "granite", "comet", "willow", "saffron", "cobalt"])
    code = f"{word}-{r.randint(1000, 9999)}"
    return f"The secret passphrase for the archive vault is {code}.", code


NEEDLE_QUESTION = "What is the secret passphrase for the archive vault? Reply with the passphrase only."
