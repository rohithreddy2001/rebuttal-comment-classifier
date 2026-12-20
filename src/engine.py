import os
import re
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

from llama_cpp import Llama
from pydantic import BaseModel, Field

from src.prompts import SYSTEM_PROMPT, build_user_prompt
from src.splitter import CommentSpan, split_report

PostureType = Literal[
    "Agree and amend",
    "Clarify",
    "Partial agree",
    "Contest with evidence",
]

CODE_TO_POSTURE: Dict[str, PostureType] = {
    "A": "Agree and amend",
    "C": "Clarify",
    "P": "Partial agree",
    "E": "Contest with evidence",
}

DEFAULT_MODEL_PATH = str(
    Path(__file__).resolve().parent.parent / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
)


class ClassifiedComment(BaseModel):
    id: int
    reviewer: str
    start: int
    end: int
    text: str
    posture: PostureType
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


def _parse_slm_lines(raw_text: str) -> Dict[int, Tuple[PostureType, float, str]]:
    """Parses compact 'id|code|confidence|reason' lines from the SLM."""
    parsed: Dict[int, Tuple[PostureType, float, str]] = {}
    for line in raw_text.splitlines():
        line = line.strip()
        if not line or "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|", 3)]
        if len(parts) < 4:
            continue
        id_match = re.search(r"\d+", parts[0])
        if not id_match:
            continue
        item_id = int(id_match.group(0))

        raw_code = parts[1].upper()
        if raw_code in CODE_TO_POSTURE:
            posture = CODE_TO_POSTURE[raw_code]
        elif "contest" in raw_code.lower():
            posture = "Contest with evidence"
        elif "partial" in raw_code.lower():
            posture = "Partial agree"
        elif "clarify" in raw_code.lower():
            posture = "Clarify"
        else:
            posture = "Agree and amend"

        try:
            confidence = max(0.0, min(1.0, float(parts[2])))
        except ValueError:
            confidence = 0.6

        reason = parts[3] or "Classified from reviewer comment."
        parsed[item_id] = (posture, confidence, reason)
    return parsed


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

        user_prompt = build_user_prompt(spans, author_notes)

        response = self.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=160,
        )

        raw_content = response["choices"][0]["message"]["content"]
        parsed_by_id = _parse_slm_lines(raw_content)

        output: List[Dict] = []
        for idx, span in enumerate(spans, start=1):
            if idx not in parsed_by_id:
                posture: PostureType = "Agree and amend"
                confidence = 0.35
                reason = "Fallback posture because SLM output could not be parsed for this item."
            else:
                raw_posture, raw_conf, raw_reason = parsed_by_id[idx]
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