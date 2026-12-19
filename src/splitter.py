import re
from dataclasses import dataclass
from typing import List, Tuple

# Matches common peer-review section headers on their own line or before a colon/dash
HEADER_PATTERN = re.compile(
    r"^\s*(?:#{1,4}\s*|\*{1,2})?"
    r"("
    r"(?:handling\s+|associate\s+|senior\s+|meta[-\s]?)?editor(?:'s)?(?:\s+(?:letter|comments?|decision|summary))?"
    r"|reviewer\s*#?\s*\d+"
    r"|referee\s*#?\s*\d+"
    r"|meta[-\s]?review(?:er)?"
    r")"
    r"(?:\s*[:\-–—]\s*|\s*\*+\s*|\s*$)",
    re.IGNORECASE | re.MULTILINE,
)

# Matches numbered lists (1., 1), [1], R1.2) or bullet markers (-, *, •) at start of a line
ITEM_START_PATTERN = re.compile(
    r"^(?:\s*)(?:"
    r"(?:[-*•▪◦])\s+"
    r"|(?:\[?\d+(?:\.\d+)*[.)\]]\s+)"
    r"|(?:[A-Z]\d+[.)\s:-]+)"
    r")"
)

# Short boilerplate lines that are usually greetings/sign-offs, not actionable comments
BOILERPLATE_PATTERN = re.compile(
    r"^\s*(?:"
    r"dear\s+.+[,:]"
    r"|sincerely[,!]?"
    r"|best\s+regards[,!]?"
    r"|kind\s+regards[,!]?"
    r"|thank\s+you(?:\s+for\s+submitting.*)?[.!]?"
    r"|overall[,:\s]+(?:this\s+is|the\s+paper)\s+(?:a\s+)?(?:well[-\s]written|interesting|nice).{0,60}[.!]?"
    r")\s*$",
    re.IGNORECASE,
)


@dataclass
class CommentSpan:
    reviewer: str
    start: int
    end: int
    text: str


def _normalize_reviewer_label(raw_header: str) -> str:
    """Standardizes headers like 'REVIEWER # 2:' -> 'Reviewer 2' or 'Editor letter' -> 'Editor'."""
    cleaned = re.sub(r"\s+", " ", raw_header.strip(" #*:-–—"))
    lower = cleaned.lower()

    if "meta" in lower:
        return "Meta-reviewer"
    if "editor" in lower:
        return "Editor"

    num_match = re.search(r"(reviewer|referee)\s*#?\s*(\d+)", lower)
    if num_match:
        return f"Reviewer {num_match.group(2)}"

    return cleaned.title()


def find_reviewer_sections(report_text: str) -> List[Tuple[str, int, int]]:
    """Splits the raw report into (reviewer_label, body_start, body_end) tuples."""
    matches = list(HEADER_PATTERN.finditer(report_text))
    if not matches:
        return [("Unknown", 0, len(report_text))]

    sections: List[Tuple[str, int, int]] = []

    # Keep any text before the first header if it is non-empty
    if report_text[: matches[0].start()].strip():
        sections.append(("Editor", 0, matches[0].start()))

    for idx, match in enumerate(matches):
        label = _normalize_reviewer_label(match.group(1))
        body_start = match.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(report_text)
        sections.append((label, body_start, body_end))

    return sections


def _trim_span(text: str, start: int, end: int) -> Tuple[int, int]:
    """Trims leading/trailing whitespace while keeping exact indices in the original report."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _split_section_into_comments(report_text: str, section_start: int, section_end: int) -> List[Tuple[int, int]]:
    """Splits one reviewer section into actionable (start, end) spans using bullets, numbering, and blank lines."""
    spans: List[Tuple[int, int]] = []
    pos = section_start
    lines = report_text[section_start:section_end].splitlines(keepends=True)

    current_start = None
    current_end = None

    for line in lines:
        line_start = pos
        line_end = pos + len(line)
        pos = line_end

        if not line.strip():
            # Blank line closes the current comment block
            if current_start is not None:
                spans.append((current_start, current_end))
                current_start = None
                current_end = None
            continue

        is_new_item = bool(ITEM_START_PATTERN.match(line))

        if current_start is None:
            current_start = line_start
            current_end = line_end
        elif is_new_item:
            # Flush previous item and start a new one
            spans.append((current_start, current_end))
            current_start = line_start
            current_end = line_end
        else:
            # Continuation of the current paragraph/bullet
            current_end = line_end

    if current_start is not None:
        spans.append((current_start, current_end))

    # Clean whitespace and filter out pure greetings/sign-offs
    cleaned_spans: List[Tuple[int, int]] = []
    for s, e in spans:
        s, e = _trim_span(report_text, s, e)
        if e <= s:
            continue
        chunk = report_text[s:e]
        if len(chunk) < 12 or BOILERPLATE_PATTERN.match(chunk):
            continue
        cleaned_spans.append((s, e))

    return cleaned_spans


def split_report(report_text: str) -> List[CommentSpan]:
    """Main entrypoint: returns ordered CommentSpan items with exact character offsets."""
    results: List[CommentSpan] = []

    for reviewer, sec_start, sec_end in find_reviewer_sections(report_text):
        for start, end in _split_section_into_comments(report_text, sec_start, sec_end):
            results.append(
                CommentSpan(
                    reviewer=reviewer,
                    start=start,
                    end=end,
                    text=report_text[start:end],
                )
            )

    return results