from src.splitter import CommentSpan

CONTEST_CHECK_PROMPT = """Does AUTHOR_NOTES directly contradict a specific factual claim or number stated in COMMENT?
Reply with ONLY one word: YES or NO."""

THREE_WAY_PROMPT = """Choose the single best response label for this peer-review comment:
- AMEND: A concrete defect, missing label, missing table, or small revision the author should fix directly.
- CLARIFY: A question, misunderstanding, or claim that can be answered by explaining existing text.
- PARTIAL: An expensive, large-scale, or out-of-scope request (such as a new user study or benchmark across many languages/models).

Examples:
COMMENT: Figure 1 legend is too small to read. -> AMEND
COMMENT: Could you explain why you chose batch size 32? -> CLARIFY
COMMENT: Run a new evaluation on 12 datasets with 500 human annotators. -> PARTIAL

Reply with ONLY one word: AMEND, CLARIFY, or PARTIAL."""


def build_contest_prompt(span: CommentSpan, author_notes: str) -> str:
    return (
        f"AUTHOR_NOTES: {author_notes.strip()}\n"
        f"COMMENT: {span.text}\n"
        "CONTRADICTS (YES/NO):"
    )


def build_three_way_prompt(span: CommentSpan) -> str:
    return f"COMMENT: {span.text}\nLABEL:"