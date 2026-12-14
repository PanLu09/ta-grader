# TA Grader

An LLM grading assistant for short-answer questions. A teaching assistant (TA) enters a question, a reference
answer, a point-by-point rubric and the student answers. The agent groups the answers, grades each one against
the rubric with quotes from the answer as evidence, checks and corrects its own grades, and sorts them into
review tiers. The TA reviews the grades in a web page, and nothing is published until the TA has decided every
answer. When the TA changes a score and gives a reason, the change is stored as a precedent, and the agent
applies it to similar answers in the current batch and in every later batch.

Built with LangGraph, FastAPI and SQLite. Runs locally or in one Docker container.

## Features

- **Rubric-based grading with evidence.** Each rubric point gets an award, a short rationale and a verbatim
  quote from the student answer. Each grade also has one or two sentences of feedback for the student.
- **Batch planning and self-correction.** One call reads the whole batch, groups answers by approach or
  misconception and states the expected level (present / partial / absent) of each rubric point per group.
  Each answer is then graded on its own; grades that disagree with their group's expectation are re-checked,
  and totals far from the group median are flagged.
- **Code checks on every grade.** Awards must be in range and on a 0.25 grid, every rubric point must be graded
  exactly once, and every quote must appear in the answer. A grade that fails is revised up to twice, then sent
  to the TA.
- **Tiered human review.** Answers are sorted into *must review*, *spot check* and *remaining*. Must-review and
  spot-check answers are shown one per page, remaining answers in piles of five cards. The TA can approve,
  change a score (with an optional reason), grade an answer again, or clear a screening flag.
- **Approval before release.** The batch run pauses with a LangGraph `interrupt()` and resumes only when the TA
  publishes. Publishing is refused until every answer has a TA decision. The model has no tool that publishes.
- **Precedents (long-term memory).** A score change with a reason becomes a precedent for that question. The
  undecided answers in the same group are locked, graded again with the precedent, and the changed ones go to
  a pile for the TA to confirm. Every later grading of the question includes its precedents.
- **Prompt-injection guardrails.** Student answers are screened by fixed patterns and then by a separate
  classifier call; flagged answers are not graded and go to the TA with the sentence marked. Feedback that
  copies the reference answer is withheld. Student text stored in a precedent is cleaned and delimited before
  it reaches a prompt. A call budget caps model calls per answer and per batch.
- **Model fallback.** Three model tiers are tried in order (an OpenAI-compatible endpoint, Gemini on Vertex AI,
  NVIDIA NIM); every attempt is logged with tokens and latency.
- **Durable state.** Questions, drafts, decisions, precedents, published grades, the audit log and paused runs
  are stored in two SQLite files and survive a restart or a new container.
- **Import and export.** Answers can be pasted one per line or uploaded as a CSV with an `answer` column.
  Published grades can be downloaded as CSV.

## How a batch is processed

```
TA: add question + rubric + answers ──► Grade N answers
                                           │
   screen_inputs   input screening: fixed patterns, then a classifier call;
                   flagged answers are not graded, they go to the TA
   plan_groups     one call reads the whole batch, groups answers by approach and
                   states the expected level (present / partial / absent) of each rubric point per group
   grade_answers   each answer graded on its own (LangGraph sub-graph): grade → code checks
                   (range, 0.25 steps, verbatim quotes) → revise up to 2 times → else escalate;
                   feedback that copies the reference answer is withheld
   compare + recheck   grades that disagree with their group's expectation are re-checked;
                   if the grader keeps its reading the answer leaves the group (plan revised)
   check_group_spread  totals more than 1 point from the group median are flagged
   save            drafts stored; answers sorted into tiers: must review / spot check / remaining
   await_approval  interrupt(): the run pauses, its state is in checkpoints.db
                                           │
TA in the web page: one answer per page (must review, spot check), piles of five cards
(answers changed by a precedent, remaining); approve, change a score (with an optional reason),
grade again, clear a screening flag; then publish
                                           │
   release         resumes the paused run; publishes only answers with a TA decision
```

The first batch of a new question has no precedents, so 30% of the answers that passed every check are
spot-checked; once the question has precedents the rate is 10%. A question can also have an attempt credit: a
minimum score for on-topic answers that earn less. Changing it on the review page recalculates unpublished
scores without model calls.

## Quick start

Requirements: Python 3.13, [uv](https://docs.astral.sh/uv/), and access to at least one of the model providers
under [Configuration](#configuration).

```
cp .env.example .env          # then fill in the values; .env is git-ignored
uv sync
uv run python -m grader.cli init-db
uv run python -m grader.web   # then open http://127.0.0.1:8000
```

`init-db` loads four sample questions, their rubrics and 109 student answers from `data/` into
`var/grader.db`. In the page: **Add a question** (rubric points must add up to the maximum score), then
**Grade N answers** on the question list. Each answer is graded in one batch only.

Command line, without the web page:

```
uv run python -m grader.cli grade-one 9.3.4      # grade one answer and print the draft
uv run python -m grader.cli grade-batch 9.3      # grade the answers of one question
```

Tests (no model calls): `uv run python -m pytest -q tests`

## Configuration

`.env` holds the model endpoints and keys (see `.env.example`). Tiers are tried in this order; a tier whose
settings are empty is skipped.

| Order | Variables | Provider |
|---|---|---|
| 1 | `LLM_PROXY_BASE_URL`, `LLM_PROXY_API_KEY`, `LLM_PROXY_MODEL`, `LLM_PROXY_REASONING_EFFORT` | Any OpenAI-compatible endpoint, for example a local proxy on 127.0.0.1 |
| 2 | `VERTEX_API_KEY`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `VERTEX_MODEL` | Gemini on Vertex AI |
| 3 | `NIM_BASE_URL`, `NIM_API_KEY`, `NIM_MODEL` | NVIDIA NIM |

The router ([`grader/llm.py`](grader/llm.py)) moves to the next tier on an API error or an empty reply. A rate
limit on the last tier left is retried after 10, 20 and 40 seconds.

Optional: `GRADER_DATA_DIR` (default `var/`), `GRADER_HOST` (default 127.0.0.1), `GRADER_PORT` (default 8000).
The guardrail switches `GUARD_INPUT_SCREENING`, `GUARD_OUTPUT_VALIDATION`, `GUARD_MEMORY_DELIMITERS` and
`GUARD_CALL_BUDGET` default to on and can be turned off for testing; the release rule has no switch.

## Docker

```
docker compose up --build          # http://127.0.0.1:8000; stop with Ctrl+C or docker compose down
```

- The two SQLite files live on the host in `var/`, mounted at `/data`: `grader.db` (questions, answers, drafts,
  decisions, precedents, published grades, audit log, model-call log) and `checkpoints.db` (LangGraph
  checkpoints of batches paused for approval). `docker compose down`, a rebuilt image or a new container
  keeps them.
- Run one writer at a time: stop a locally started `python -m grader.web` that uses `var/` before starting the
  container. Do not open the files in `var/` with another SQLite program while the container runs; stop it
  first (`docker compose stop`), then copy or inspect them.
- The port is published on the host's 127.0.0.1 only. The container reaches a model proxy on the host through
  `host.docker.internal`.
- `.env` is passed at run time; `.dockerignore` is an allow list, so `.env` and the databases are not in the
  image. The container runs as a non-root user.

## Project layout

```
grader/              graphs, approval rules, precedents, guardrails, model router, storage
  web/               FastAPI app, templates, static files
tests/               pytest tests (no model calls)
data/mohler/         sample dataset subset
data/rubrics/        rubrics for the sample questions
Dockerfile, compose.yaml, .dockerignore, .env.example, pyproject.toml, uv.lock
```

## Sample data

The sample questions and answers come from the UNT Computer Science Short Answer Dataset v2.0 (M. Mohler,
R. Bunescu, R. Mihalcea, "Learning to Grade Short Answer Questions using Semantic Similarity Measures and
Dependency Graph Alignments", ACL HLT 2011), distributed under the GNU GPL. Source, licence and citation:
[`data/mohler/README.md`](data/mohler/README.md). `uv run python -m grader.cli prepare-data` downloads the
original archive again, checks its SHA-256 and rewrites `data/mohler/`. The rubrics in
[`data/rubrics/`](data/rubrics/) were written for this project; the dataset has reference answers but no
rubrics.

## Limitations

- No login: built for one TA on one computer. The web server binds 127.0.0.1 by default.
