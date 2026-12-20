import os
import re
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

from llama_cpp import Llama
from pydantic import BaseModel, Field

from src.prompts import (
    CONTEST_CHECK_PROMPT,
    THREE_WAY_PROMPT,
    build_contest_prompt,
    build_three_way_prompt,
)
from src.splitter import CommentSpan, split_report

PostureType = Literal[
    "Agree and amend",
    "Clarify",
    "Partial agree",
    "Contest with evidence",
]

WORD_TO_POSTURE: Dict[str, PostureType] = {
    "AMEND": "Agree and amend",
    "CLARIFY": "Clarify",
    "PARTIAL": "Partial agree",
    "CONTEST": "Contest with evidence",
}

DEFAULT_REASONS: Dict[PostureType, str] = {
    "Agree and amend": "Valid critique; update the manuscript to address this point.",
    "Clarify": "Point appears already covered or needs clearer explanation in the text.",
    "Partial agree": "Reasonable direction, though the full request may be out of scope.",
    "Contest with evidence": "Reviewer claim conflicts with evidence provided in author notes.",
}

DEFAULT_MODEL_PATH = str(
    Path(__file__).resolve().parent.parent / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
)

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "not", "but", "you", "your", "please", "add", "show", "shows",
    "could", "would", "how", "what", "when", "where", "which", "about", "into",
}


class ClassifiedComment(BaseModel):
    id: int
    reviewer: str
    start: int
    end: int
    text: str
    posture: PostureType
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


def _has_topic_overlap(comment_text: str, author_notes: str, min_shared: int = 2) -> bool:
    """Prevents a 1.5B model from applying author_notes to unrelated comments."""
    def tokens(s: str) -> set:
        return {
            t
            for t in re.findall(r"[a-z0-9]+", s.lower())
            if (len(t) >= 3 or t.isdigit()) and t not in _STOPWORDS
        }

    return len(tokens(comment_text) & tokens(author_notes)) >= min_shared


def _parse_single_output(raw_text: str) -> Tuple[PostureType, float, str]:
    upper = raw_text.upper()
    for word, posture in WORD_TO_POSTURE.items():
        if re.search(rf"\b{word}\b", upper):
            return posture, 0.80, DEFAULT_REASONS[posture]
    return "Agree and amend", 0.35, "Fallback posture because SLM output could not be parsed."


def _apply_contest_guardrail(
    posture: PostureType,
    confidence: float,
    reason: str,
    author_notes: Optional[str],
) -> Tuple[PostureType, float, str]:
    """Blocks unjustified 'Contest with evidence' when no author evidence notes are provided."""
    has_notes = bool(author_notes and author_notes.strip())
    if posture == "Contest with evidence" and not has_notes:
        return (
            "Clarify",
            round(min(confidence, 0.55), 2),
            f"{reason} (Downgraded from Contest: no author_notes evidence provided.)",
        )
    return posture, round(confidence, 2), reason.strip()


class RebuttalClassifierEngine:
    def __init__(self, model_path: Optional[str] = None, n_ctx: int = 2048):
        self.model_path = model_path or os.environ.get("SLM_MODEL_PATH", DEFAULT_MODEL_PATH)
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model file not found at {self.model_path}. "
                "Download qwen2.5-1.5b-instruct-q4_k_m.gguf into models/ first."
            )

        physical_cores = max(1, (os.cpu_count() or 4) // 2)
        self.llm = Llama(
            model_path=self.model_path,
            n_ctx=n_ctx,
            n_batch=512,
            n_gpu_layers=0,
            n_threads=physical_cores,
            verbose=False,
        )

    def classify_report(
        self,
        report_text: str,
        author_notes: Optional[str] = None,
    ) -> List[Dict]:
        spans: List[CommentSpan] = split_report(report_text)
        if not spans:
            return []

        has_notes = bool(author_notes and author_notes.strip())
        output: List[Dict] = []

        for idx, span in enumerate(spans, start=1):
            is_contest = False
            if has_notes and _has_topic_overlap(span.text, author_notes or ""):
                c_resp = self.llm.create_chat_completion(
                    messages=[
                        {"role": "system", "content": CONTEST_CHECK_PROMPT},
                        {"role": "user", "content": build_contest_prompt(span, author_notes or "")},
                    ],
                    temperature=0.0,
                    max_tokens=4,
                )
                c_raw = c_resp["choices"][0]["message"]["content"].strip().upper()
                is_contest = c_raw.startswith("YES")

            if is_contest:
                posture: PostureType = "Contest with evidence"
                confidence = 0.85
                reason = DEFAULT_REASONS[posture]
            else:
                response = self.llm.create_chat_completion(
                    messages=[
                        {"role": "system", "content": THREE_WAY_PROMPT},
                        {"role": "user", "content": build_three_way_prompt(span)},
                    ],
                    temperature=0.0,
                    max_tokens=6,
                )
                raw_content = response["choices"][0]["message"]["content"]
                raw_posture, raw_conf, raw_reason = _parse_single_output(raw_content)
                posture, confidence, reason = _apply_contest_guardrail(
                    raw_posture, raw_conf, raw_reason, author_notes
                )

            record = ClassifiedComment(
                id=idx,
                reviewer=span.reviewer,
                start=span.start,
                end=span.end,
                text=span.text,
                posture=posture,
                confidence=confidence,
                reason=reason,
            )
            output.append(record.model_dump())

        return output