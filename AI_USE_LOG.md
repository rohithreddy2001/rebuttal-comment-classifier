# AI Use Log

I used Gemini to draft starter code for `app.py`, `src/engine.py`, `src/prompts.py`, and `evaluate.py`, and to help fix a few bugs when things broke. Everything was run, debugged, and benchmarked locally on my Windows CPU.

## What I Took From AI
- Starter code for the Streamlit UI (`app.py`), CSS overrides for the light theme, and `evaluate.py`.
- Suggestions for fixing `OSError 0xc000001d` on CPU (`llama-cpp-python==0.2.90`).
- Ideas for changing the prompt format once batched prompting stopped scaling on Qwen 2.5 1.5B.

## What I Actually Caught and Fixed
- **Broken `app.py` (`NameError` & indentation):** After editing `render_summary_strip`, the page went blank in Chrome and threw `NameError: name 'main' is not defined` at line 442. I checked with `Select-String -Path app.py -Pattern "def main|if __name__"`, saw `def main()` was missing, restored it, and fixed the `if __name__ == "__main__":` indentation before verifying the UI loaded.
- **Unparsed SLM output (`0.125` macro-F1):** `evaluate.py` returned `0.125` macro-F1 because every item hit the fallback (`Agree and amend`). I printed the raw completion and saw the model was outputting `1. A / 2. C / 3. E / 4. P / 5. C` instead of `id|code|confidence|reason`, so I updated `_parse_slm_lines()` to accept both formats. That brought macro-F1 to `0.542` (`12.36s/report`).
- **Row-shift bug (`0.268` macro-F1, `12.5%` false contest):** Tightening the batched prompt made comment #1 (Editor) pull `author_notes` from Table 2 and shifted comments #2–#4 off by one. Moving to one call per comment stopped the shifting.
- **`P|` collapse (`0.091` macro-F1):** Single-letter codes (`A`/`C`/`P`/`E`) caused the 1.5B model to output `P|` on every single comment (even #4, where its own text said the reviewer was asking for clarification). Switching to full words (`AMEND`, `CLARIFY`, `PARTIAL`, `CONTEST`) fixed the collapse and dropped runtime to `3.84s/report`, though putting `AMEND` first caused over-prediction (`7/9`) and putting `CONTEST` first pushed false contests to `25.0%`.
- **Final check:** Splitting out a binary `CONTEST` check gated by `_has_topic_overlap` (at least 2 shared non-stopword tokens/digits) plus a 3-way `AMEND`/`CLARIFY`/`PARTIAL` call gave the final `evaluate.py` result on `data/practice_set.json`: `1.000` boundary F1, `100.0%` attribution, `0.708` macro-F1, `0.0%` false contest rate, and `5.79s/report`.