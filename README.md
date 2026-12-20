# Rebuttal Comment Classifier

Splits pasted peer-review reports into individual comments, attributes each comment to its reviewer with exact character offsets, and recommends one of four response postures using a local quantized Small Language Model running strictly on CPU.

## Method & Architecture

The pipeline separates deterministic structure extraction from semantic classification:

1. **Deterministic Splitting & Attribution (`src/splitter.py`):** Regex rules detect reviewer headers (`Editor`, `Reviewer #N`, `Referee N`, `Meta-reviewer`) and numbered/bulleted comment boundaries. Spans are sliced directly from the raw report string, guaranteeing `report[start:end] == text` with zero LLM offset hallucinations.
2. **Decoupled Local CPU SLM Classification (`src/engine.py`, `src/prompts.py`):** Uses **Qwen 2.5 1.5B Instruct (`Q4_K_M`)** via `llama-cpp-python==0.2.90` with `n_gpu_layers=0` and `n_threads = max(1, cpu_count // 2)`. Each comment is classified independently in at most two tiny calls:
   - **Binary `CONTEST` check (only when `author_notes` is non-empty and shares ≥ 2 non-stopword tokens/digits with the comment):** Asks whether `author_notes` directly contradicts a factual claim in *that* comment (`YES`/`NO`).
   - **Focused 3-way classification:** Hides `author_notes` and asks for one word (`AMEND`, `CLARIFY`, or `PARTIAL`).
3. **Safety Guardrail & Validation:** Pydantic (`ClassifiedComment`) validates schema and confidence bounds. If `author_notes` is empty, any `Contest with evidence` output is automatically downgraded to `Clarify` with confidence capped at `0.55`.

## Why I Chose This Method

- **Hybrid deterministic + SLM over pure LLM:** Small CPU models frequently miscount character indices and drop list boundaries. Deterministic slicing guarantees 100% exact spans and keeps the SLM focused strictly on posture classification.
- **1.5B Q4_K_M over 3B / JSON grammar mode:** On the development Windows CPU, `3B Q4_K_M` with `json_object` grammar took **84.01s/report** (and `43.36s` tuned). Moving to `1.5B Q4_K_M` cut JSON-mode latency to **43.97s**, and switching to single-word unconstrained outputs (`max_tokens=4–6`) brought runtime down to **5.79s/report**—more than 5× faster than the 30s target.
- **Decoupled binary + 3-way over batched 4-way prompting:** Testing showed a 1.5B model drifts across rows in batched prompts (shifting comment #2's reason onto #1), collapses onto single-letter codes (`P`), and over-triggers `CONTEST` whenever `author_notes` is present. Isolating the `CONTEST` check with a lexical overlap guard eliminated false contests while raising macro-F1 from **0.439** to **0.708**.

## Setup & Usage

```bash
python -m venv venv
venv\Scripts\activate   # Windows; use `source venv/bin/activate` on macOS/Linux
pip install -r requirements.txt
python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='Qwen/Qwen2.5-1.5B-Instruct-GGUF', filename='qwen2.5-1.5b-instruct-q4_k_m.gguf', local_dir='models')"