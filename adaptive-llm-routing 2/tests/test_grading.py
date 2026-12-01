from routing.grading import (extract_choice_letter, extract_last_boxed, grade_math, grade_mcq,
                             normalize_answer)


def test_boxed_nested_braces_and_last_wins():
    assert extract_last_boxed(r"so \boxed{1} then \boxed{\frac{3}{4}}") == r"\frac{3}{4}"
    assert extract_last_boxed(r"\boxed{\{1,2\}}") == r"\{1,2\}"
    assert extract_last_boxed("no answer here") is None
    assert extract_last_boxed(r"unterminated \boxed{12") is None


def test_normalization_matches_midterm_cases():
    assert normalize_answer(r"(-1,\,0]") == normalize_answer("(-1,0]")
    assert normalize_answer(r"\dfrac{1}{2}") == normalize_answer(r"\frac{1}{2}")
    assert normalize_answer(r"\left(1,2\right)") == "(1,2)"
    assert normalize_answer(r"5\text{ cm}") == "5cm"


def test_grade_math_statuses():
    assert grade_math(r"\boxed{18}", r"... \boxed{18}", "stop")["correct"] is True
    wrong = grade_math(r"\boxed{18}", r"\boxed{19}", "stop")
    assert wrong["correct"] is False
    truncated = grade_math(r"\boxed{18}", "working out the roots...", "length")
    assert truncated["grading_status"] == "truncated_no_answer" and not truncated["correct"]
    assert grade_math(r"\boxed{18}", "no box", "stop")["grading_status"] == "missing_boxed_answer"


def test_mcq_patterns():
    assert extract_choice_letter("reasoning...\nAnswer: C") == "C"
    assert extract_choice_letter("The answer is (H).") == "H"
    assert extract_choice_letter("**Answer: B**") == "B"
    assert extract_choice_letter(r"final \boxed{D}") == "D"
    assert extract_choice_letter("Answer: A then later Answer: F") == "F"
    assert extract_choice_letter("Answer: Paris") is None  # a word, not a letter
    assert extract_choice_letter("I am not sure") is None


def test_grade_mcq():
    assert grade_mcq("C", "Answer: C", "stop")["correct"] is True
    assert grade_mcq("C", "Answer: D", "stop")["correct"] is False
    assert grade_mcq("C", "rambling", "length")["grading_status"] == "truncated_no_answer"
