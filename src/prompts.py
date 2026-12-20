from typing import List, Optional
from src.splitter import CommentSpan

SYSTEM_PROMPT = """Classify each peer-review comment into ONE posture code:
A = Agree and amend (valid critique; author should revise the manuscript)
C = Clarify (reviewer missed or misread something already explained in the paper)
P = Partial agree (reasonable direction, but requested change is infeasible or out of scope)
E = Contest with evidence (reviewer is factually wrong AND AUTHOR_NOTES give explicit counter-evidence)

SAFETY RULE:
- Never output E unless AUTHOR_NOTES directly contradict the reviewer's factual claim. If AUTHOR_NOTES is NONE, use C or P instead.

Output EXACTLY one line per comment in this format (no extra text):
id|code|confidence|reason (max 8 words)
Example:
1|A|0.88|Valid gap; add requested CPU runtime table.
2|C|0.75|Already described; clarify handling of missing notes."""


def build_user_prompt(spans: List[CommentSpan], author_notes: Optional[str] = None) -> str:
    notes_text = author_notes.strip() if author_notes and author_notes.strip() else "NONE"
    lines = [
        f"{idx}. [{span.reviewer}] {span.text}"
        for idx, span in enumerate(spans, start=1)
    ]
    return f"AUTHOR_NOTES: {notes_text}\nCOMMENTS:\n" + "\n".join(lines)