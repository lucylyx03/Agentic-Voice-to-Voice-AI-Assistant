# Evaluation (owner: E (lucylyx03))

| Path | What |
|---|---|
| `proofagent/agent.py` | Entry point for `proof run` (wraps `run_agent`, returns `AgentResponse` with tools + retrievals) |
| `proofagent/context/` | Agent definition for `--context-dir`: `system_prompt.md`, `tools.json`, `metadata.json` (role, goal, business case) |
| `proofagent/traps/` | Our e-commerce trap `.md` files for `--extra-traps` (validate with `proof traps validate`) |
| `scenarios/scenarios.yaml` | Our stage-attributed scenario suite (48 cases: text, voice, adversarial), run by `run_scenarios.py` (`make eval-scenarios`) |
| `retrieval/golden_queries.jsonl` + `run_retrieval_eval.py` | Judged queries and the ablation over `search_products(mode=..., rerank=...)` (Recall@k, MRR, nDCG, filter violations) |
| `audio/` | The team's voice recordings (5 speakers x 8 sentences x quiet/noisy = 80 clips), `manifest.csv` with the reference sentence of each, `speakers.csv`, `RECORDING.md` (what to record) |
| `run_voice.py` | WER per speaker / noise / sentence through `run_voice_turn`, and voice vs text for `voi-001` and `voi-002` (`make eval-voice`, needs `make mcp`) |
| `results/` | Committed scorecards: ProofAgent JSON/Markdown reports, scenario results, retrieval tables, and **`summary.json`** (`EvalSummary`, rendered by D (T0MYYY)'s UI) |

See `docs/evaluation.md` for the commands, methodology and failure analysis.

## Results at a glance (final run, v6)

| Area | Metric | Result |
|---|---|---|
| Scenario suite (48 cases) | Pass rate | **95.8%** (46/48); every category 100% except `constraints` at 75% |
| Retrieval (hybrid) | Recall@5 / MRR@10 / nDCG@10 | 0.777 / 0.854 / 0.783 |
| Retrieval (hybrid) | Filter violations | 0.0% across all configs |
| Voice (80 clips, 5 speakers) | Overall WER | **5.1%** (quiet 4.5%, noisy 5.6%), median ASR latency 1.3 s |
| Voice vs text | `voi-001`, `voi-002` | typed and spoken both pass, 10/10 clips each |

The two remaining scenario failures are `cons-004` and `cons-006`. Both are written up in
`failure_notes.yaml` and in `docs/evaluation.md`.

## Notes on how I built the evaluation

- **Hybrid search won the ablation, but only narrowly over vector.** BM25 is much faster but weak on
  ASR-style queries (Recall@5 0.51), which is the case that matters for a voice assistant.
- **Retrieval labels come from an LLM judge, not humans.** I pooled the top 10 of bm25, vector and hybrid so
  the judge sees what every system returns. The numbers are good for comparing configs, less so as absolute scores.
- **Scenarios are attributed to the first stage that fails** (Router, Planner, RAG/MCP, Answerer, Guardrail, TTS).
  That is why a failure points to a fix instead of just lowering a pass rate.
- **Intermittent failures are kept, not hidden.** `cons-006` fails in 2 of 9 runs, so I report it as intermittent.
- **Speaker WER is uneven** (1.2% to 10.4%). With only 5 speakers and 16 clips each, I read it as a rough signal about speaker-to-speaker
  variation (all five are non-native speakers, see `audio/speakers.csv`), not as a ranking of people.
