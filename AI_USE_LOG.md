# AI Use Log

**Tool used:** Gemini (web chat) for architecture brainstorming, starter code drafting (`splitter.py`, `engine.py`, `prompts.py`, `evaluate.py`, `app.py`), Windows CPU troubleshooting, and Streamlit CSS fixes.

## Where AI Helped
- Proposed the hybrid architecture separating deterministic regex span slicing (`splitter.py`) from local SLM posture classification (`engine.py`).
- Helped diagnose Windows `OSError 0xc000001d` and pin `llama-cpp-python==0.2.90` with pre-built CPU wheels.
- Drafted the Streamlit "ink-on-paper" UI (`app.py`) and added explicit CSS overrides for dark-theme browser contrast issues on uploaders, tabs, labels, and dropdowns.
- Helped iterate from a slow batched `json_object` grammar prompt to the final decoupled binary `CONTEST` check + lexical overlap guard + 3-way per-comment classifier.

## How I Verified & Corrected AI Output
- **Syntax & runtime bugs:** Caught an `unterminated triple-quoted string literal` in `render_summary_strip()` and a missing/mis-indented `def main()` in `app.py` by running Python and inspecting line numbers with PowerShell (`Select-String`).
- **Model behavior inspection:** When `evaluate.py` dropped to `0.125` macro-F1 (all fallbacks) and later `0.091` (all `Partial agree`), I ran targeted PowerShell diagnostic snippets to print the exact raw SLM strings (`1. A`, `P|...`) and exposed why the parser and single-letter prompt were failing.
- **Prompt leakage & row-shifting:** Identified that the 1.5B model echoed few-shot examples verbatim and shifted reasons off by one across batched comments; verified each prompt revision with `python evaluate.py`.
- **Visual UI verification:** Tested the Streamlit app in the browser after each CSS change, catching invisible dark-mode widgets, upload buttons, and the inactive `Raw JSON` tab before finalizing.
- **CPU-only & latency checks:** Verified `n_gpu_layers=0` runs strictly on CPU and recorded actual wall-clock runtimes (`84.01s` → `43.36s` → `43.97s` → `12.36s` → `5.79s/report`) rather than relying on estimates.
- **Output encoding:** Caught and handled UTF-8 BOM / Windows PowerShell encoding issues when reading text files and writing `out.json`.
