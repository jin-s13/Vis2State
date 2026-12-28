"""Render a multiple choice question in the original option order."""


def validate_options(options):
    if (
        not isinstance(options, list)
        or len(options) not in (2, 3, 4)
        or any(not isinstance(x, str) or not x.strip() or x != x.strip() for x in options)
        or len(set(options)) != len(options)
    ):
        raise ValueError(
            "Official MCQ options must be two, three or four unique nonempty trimmed strings"
        )
    return "ABCD"[: len(options)]


def render_question(question, options):
    letters = validate_options(options)
    if not isinstance(question, str) or not question.strip():
        raise ValueError("MCQ question must be nonempty")
    return (
        question
        + "\n\nOfficial answer choices (original order):\n"
        + "\n".join(f"({letter}) {option}" for letter, option in zip(letters, options))
    )
