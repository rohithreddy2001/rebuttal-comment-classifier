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
```

*Note:* `llama-cpp-python==0.2.90` is pinned because newer pre-built CPU wheels triggered Windows `OSError 0xc000001d` (illegal instruction) on the development CPU.

```bash
# CLI
python classify.py data/sample_report.txt data/sample_notes.txt > out.json

# Evaluation on practice set
python evaluate.py

# Web UI (Streamlit)
streamlit run app.py
```

## Practice-Set Results

Evaluated via `evaluate.py` on `data/practice_set.json` (2 reports, 9 labeled comments, CPU-only inference):

| Metric | Result | Target | Status |
| :--- | :---: | :---: | :---: |
| Comment boundary F1 | **1.000** | ≥ 0.85 | Pass |
| Reviewer attribution | **100.0%** | ≥ 95% | Pass |
| Posture macro-F1 | **0.708** | ≥ 0.60 | Pass |
| False contest rate | **0.0%** | ≤ 5% | Pass |
| Avg runtime / report | **5.79s** | < 30s | Pass |

### Confusion Matrix (final run — rows = gold, cols = predicted)

| Gold \ Pred | Agree & amend | Clarify | Partial agree | Contest w/ evidence |
| :--- | :---: | :---: | :---: | :---: |
| **Agree and amend** | 3 | 0 | 0 | 0 |
| **Clarify** | 2 | 1 | 0 | 0 |
| **Partial agree** | 1 | 0 | 1 | 0 |
| **Contest with evidence** | 0 | 0 | 0 | 1 |

### Iteration Summary

| Configuration | Macro-F1 | False Contest | Avg Runtime |
| :--- | :---: | :---: | :---: |
| 1.5B batched pipe-delimited (strict parser, fell back) | 0.125 | 0.0% | 5.64s |
| 1.5B batched pipe-delimited (flexible parser) | 0.542 | 0.0% | 12.36s |
| 1.5B batched tightened prompt (row-shift errors) | 0.268 | 12.5% | 12.37s |
| 1.5B per-comment single-letter codes (`A`/`C`/`P`/`E`) | 0.091 | 0.0% | 8.68s |
| 1.5B per-comment full words (`AMEND` first) | 0.442 | 0.0% | 3.84s |
| 1.5B per-comment full words (`CONTEST` first + 4-shot) | 0.439 | 25.0% | 4.65s |
| **1.5B binary `CONTEST` + overlap guard + 3-way (final)** | **0.708** | **0.0%** | **5.79s** |

## Analysis of 5 Errors

Cases 1–3 are the **3 remaining errors** in the final run; cases 4–5 are **2 key diagnostic errors** from earlier iterations that drove the final architecture.

1. **`report_1_with_notes | Reviewer 2` (Final run) — Gold: `Partial agree`, Pred: `Agree and amend`**
   - *Comment:* `"- Add a comparison against a 70B commercial model across 10 languages."`
   - *Cause:* The 1.5B model treated an expensive multi-language commercial benchmark as a standard revision request.
   - *Next fix:* Add concise scope/cost-signal examples (commercial APIs, large-scale multilingual sweeps) to the `PARTIAL` description.
2. **`report_2_no_notes | Reviewer 1` (Final run) — Gold: `Clarify`, Pred: `Agree and amend`**
   - *Comment:* `"2. The paper never mentions the quantization format used."`
   - *Cause:* Phrased as an omission (`"never mentions"`). Without access to the manuscript text, the model defaults to amending rather than assuming the detail is already present.
   - *Next fix:* Accept optional manuscript snippets alongside `author_notes` so the classifier can verify whether a mentioned detail already exists.
3. **`report_2_no_notes | Reviewer 1` (Final run) — Gold: `Clarify`, Pred: `Agree and amend`**
   - *Comment:* `"3. Table 4 miscalculates the F1 score for the baseline model."`
   - *Cause:* Alleges a calculation error with no counter-evidence in `author_notes`, so the model conservatively recommends amending.
   - *Next fix:* Route unverified numerical disputes without `author_notes` to `Clarify` so authors double-check before committing to a rewrite.
4. **`report_1_with_notes | Editor` (Earlier batched run — resolved) — Gold: `Agree and amend`, Pred: `Contest with evidence`**
   - *Comment:* `"Please revise the manuscript to address the reviewers' concerns below."`
   - *Cause:* In the batched 4-way prompt, the 1.5B model shifted `author_notes` for Table 2 onto comment #1, driving false-contest rate to `12.5%` (and `25.0%` in the 4-way per-comment run).
   - *Fix applied:* Replaced with a per-comment binary `CONTEST` check gated by lexical token overlap (`>= 2` shared non-stopword tokens/digits), reducing false contests to `0.0%`.
5. **`report_1_with_notes | Reviewer 1` (Earlier `A/C/P/E` run — resolved) — Gold: `Agree and amend`, Pred: `Partial agree`**
   - *Comment:* `"1. The evaluation section omits runtime measurements on CPU. Please add a table."`
   - *Cause:* Single-letter codes carried too little semantic signal for the 1.5B model under `temperature=0.0`, causing total collapse onto `P|` (macro-F1 `0.091`).
   - *Fix applied:* Switched from single-letter codes to full words (`AMEND`, `CLARIFY`, `PARTIAL`, `CONTEST`).
