"""Extract and grade explicit math answers while recording failure modes."""

import os
import re
from functools import lru_cache
from fractions import Fraction


BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
FINAL_LINE = re.compile(r"(?im)^\s*(?:####|(?:final\s+)?answer\s*:)\s*(.+?)\s*$")
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d*)?|\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?"
NUMBER_PATTERN = re.compile(rf"({NUMBER})(?:\s*/\s*({NUMBER}))?(%)?")
LATEX_FRACTION = re.compile(r"([+-]?)\\(?:dfrac|tfrac|frac)\{([^{}]+)\}\{([^{}]+)\}")


def balanced_boxes(text):
    for match in BOX.finditer(text):
        nesting = 1
        for position in range(match.end(), len(text)):
            char = text[position]
            if char == "{":
                nesting += 1
            elif char == "}":
                nesting -= 1
                if nesting == 0:
                    yield match.start(), text[match.end():position]
                    break


def extract_answer(text):
    text = re.split(r"(?im)\n\s*(?:problem|question)\s*:", text, maxsplit=1)[0]
    explicit = [*balanced_boxes(text), *((match.start(), match[1]) for match in FINAL_LINE.finditer(text))]
    if explicit:
        return max(explicit, key=lambda hit: hit[0])[1].strip()
    lines = text.strip().splitlines()
    if lines and numeric_value(lines[-1]) is not None:
        return lines[-1].strip()
    return None


def clean_answer(value):
    clean = value.strip().strip("$").strip()
    clean = clean.replace("−", "-").replace(r"\%", "%").replace(r"\,", "")
    return clean.rstrip(".").strip()


def numeric_value(value):
    clean = clean_answer(value)
    fraction = LATEX_FRACTION.fullmatch(clean)
    if fraction:
        clean = f"{fraction[2]}/{fraction[3]}"
    match = NUMBER_PATTERN.fullmatch(clean)
    if not match or len(clean) > 80:
        return None
    try:
        result = Fraction(match[1].replace(",", ""))
        if match[2]:
            result /= Fraction(match[2].replace(",", ""))
        if fraction and fraction[1] == "-":
            result = -result
        return result / 100 if match[3] else result
    except (ValueError, ZeroDivisionError):
        return None


@lru_cache(maxsize=2048)
def parse_math(value):
    from math_verify import LatexExtractionConfig, parse

    return parse(
        r"\boxed{" + value + "}",
        extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback",
        extraction_mode="first_match",
        parsing_timeout=None if os.name == "nt" else 3,
    )


def grade_answer(text, reference, benchmark):
    prediction = extract_answer(text)
    if not prediction:
        return {"answer": prediction, "correct": False, "grade_status": "missing_answer"}
    gold = clean_answer(reference)
    predicted = clean_answer(prediction)
    gold_number, predicted_number = numeric_value(gold), numeric_value(predicted)
    if gold_number is not None and predicted_number is not None:
        correct = gold_number == predicted_number
        status = "exact_numeric"
    elif benchmark != "math500":
        correct = False
        status = "unparsed_numeric"
    elif predicted == gold:
        correct = True
        status = "exact_text"
    else:
        from math_verify import verify

        gold_expression = parse_math(gold)
        predicted_expression = parse_math(predicted)
        correct = bool(gold_expression and predicted_expression) and verify(
            gold_expression, predicted_expression, timeout_seconds=None if os.name == "nt" else 3
        )
        status = "symbolic" if gold_expression and predicted_expression else "unparsed_symbolic"
    return {"answer": prediction, "correct": bool(correct), "grade_status": status}
