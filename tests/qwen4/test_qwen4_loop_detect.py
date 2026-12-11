import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "qwen4"))

from loop_detect import analyze  # noqa: E402


def test_repeated_sentence_with_filler_is_a_loop():
    text = "".join(f"Hmm, step {i}.\nLet me read lines 215 to 235 of the file.\nOK.\n" for i in range(12))
    r = analyze(text)
    assert r["loop"] and r["unit_repeats"] >= 8


def test_periodic_tail_without_sentence_breaks_is_a_loop():
    r = analyze("Starting the answer now " + "and then we check again " * 30)
    assert r["loop"] and r["tail_repeats"] >= 4


def test_normal_prose_is_not_a_loop():
    text = " ".join(f"Step {i}: we compute the value number {i * i} and move to the next item." for i in range(40))
    assert not analyze(text)["loop"]


def test_code_with_repeated_short_lines_is_not_a_loop():
    text = "\n".join(f"def f{i}(x):\n    if x is None:\n        return None\n    return x + {i}\n" for i in range(20))
    assert not analyze(text)["loop"]


def test_counts_chinese_characters():
    assert analyze("Existem de两种 formas de fazer isso.")["cjk_chars"] == 2
