# Tests and evaluation

Run the commands below from the repository root. Install the project and test
dependencies in the project virtual environment first:

```bash
python3 -m venv venv
venv/bin/python -m pip install -e '.[test]'
```

## Layout

| Path | Purpose |
| --- | --- |
| `unit/` | Automated, offline tests for retrieval, context budgets, live-schedule failure handling, evaluation inputs, and the independent constraint scorer. |
| `evaluation/` | The benchmark runner, shared RAGAS support, and constraint scorer. |
| `benchmarks/` | Opt-in browser initialization microbenchmark. |
| `fixtures/` | Versioned benchmark questions and references. |
| `results/` | Saved benchmark results; record the fixture and index fingerprints when comparing runs. |

## Offline tests

```bash
venv/bin/python -m pytest -q
```

The offline suite does not make API calls, download model weights, or launch a
browser. It includes a temporary Chroma index with deterministic fake embeddings,
as well as test doubles for query planning and reranking. These tests verify
specific behavior; they do not establish quality on real user questions or
measure real-model accuracy.

Schedule tests simulate browser/network failures, bounded retries, login timeout,
parsing and embedding failures, and resource cleanup. A fake-model agent test
verifies that an unavailable schedule ends the current turn with a fixed notice,
without another model call or fabricated schedule details.

Context tests use deterministic fake token counts and summary responses. They
cover input/output reserves, system prompt and schema overhead, exact budget
boundaries, checks after tool execution, parallel and sequential tool pairing,
complete-turn summary batches, rolling summaries, and rejection of indivisible
oversized turns. They also verify that compressed messages replace graph history
and that schedule failures still produce the fixed reply. These tests validate
budget enforcement and message structure, not summary quality from a real model.

## Catalog evaluation

The evaluator uses the actual `CatalogRetriever.search()` path, including the
LLM query planner, shared filtering, dense and sparse retrieval, and reranking.
It requires:

- A configured `OPENAI_API_KEY` in the environment or repository-root `.env`.
- A built Chroma catalog index at `db/uw_chroma_db` (see the root README).
- Network access for OpenAI requests and, if not cached, the cross-encoder
  model download. Retrieval and RAGAS scoring incur API costs.

Run the current benchmark:

```bash
venv/bin/python -m tests.evaluation.eval_benchmark
```

By default, the runner reads `tests/fixtures/benchmark.json` and writes a
final report to `tests/results/benchmark_<UTC timestamp>.json`. The report
includes per-case results, summary scores, model configuration, runtime package
versions, and fixture and index fingerprints. The runner checks the reference
descriptions against the index before evaluation. Use `--help` for `--dataset`,
`--index`, `--output`, and `--overwrite`. Replacing an existing report or
checkpoint requires `--overwrite`. Compare scores using matching fixture and
index hashes, model configuration, and dependency versions.

The runner appends `.partial.json` to the output filename to name the checkpoint.
It updates the checkpoint after each retrieval attempt, preserving per-case
results and the contexts supplied to RAGAS even if scoring fails later.

The saved 200-case run matches the current fixture's SHA-256.
[Final report](results/benchmark_20261110T034524898819Z.json) ·
[Retrieval checkpoint](results/benchmark_20261110T034524898819Z.json.partial.json)

The benchmark contains 200 questions across three categories.

- **Factual:** 100 questions name a course and 40 describe it in natural language
  without a course code. RAGAS context precision and context recall evaluate
  retrieved contexts against the target course's complete catalog description.
  A target-course hit means the course appears among the results.
  The report separates the two query types and includes their case counts,
  successful retrievals, failures, target hits, and RAGAS averages. Retrieval
  failures count toward group totals. RAGAS averages use only factual cases with
  successful retrievals.
  The groups appear under `summary.factual_by_query_type.course_code` and
  `summary.factual_by_query_type.natural_language` in the result JSON.
- **Discovery:** 30 topic questions each have an incomplete list of known
  relevant courses. A known-course hit is useful evidence, but a miss does not
  mean all returned courses are irrelevant.
- **Constraints:** 30 questions are assessed against independent predicates
  over the index metadata. The report includes known-eligible counts, returned
  violations and unknowns, positive-case hits, and correct empty responses.
  Unknown returned metadata is included in violations and counted separately.

These are synthetic cases, not a representative or independently reviewed set
of student questions. The natural-language queries were written with the target
descriptions available, and another course may also be relevant; target hit and
reference-based RAGAS scores are not exhaustive relevance judgments. The full
reference description measures coverage of that description, including details
not necessarily requested by the question. Discovery labels are incomplete. A
zero-match constraint result means there is
no *known* match in the index, not necessarily none in the real catalog. Source
metadata may itself be incorrect or missing; for example, ingestion can confuse
unknown and absent prerequisites. The scorer uses exact department metadata and
does not resolve cross-listed courses. Constraint scores do not measure topical
relevance or final agent answer quality.

## Browser microbenchmark

```bash
venv/bin/python -m tests.benchmarks.browser_latency
```

This opt-in script requires the Playwright Chromium binary (`venv/bin/python -m
playwright install chromium`). It measures browser/page initialization in a
small synthetic experiment; it does not measure full schedule retrieval,
production `BrowserPool` behavior, concurrent throughput, or end-to-end latency.
