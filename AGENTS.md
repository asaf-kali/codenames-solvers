# AGENTS.md

Guidance for AI coding agents working in this repository.

## Project

Player algorithms (solvers) for the Codenames board game, built on the [`codenames`](https://github.com/asaf-kali/codenames) package (game models and rules).
It powers [the-spymaster-bot](https://github.com/asaf-kali/the-spymaster-bot).

- Python 3.12 only (`requires-python = ">=3.12,<3.13"`).
- Dependencies are managed with [uv](https://docs.astral.sh/uv/); tasks run with [just](https://just.systems/).

## Layout

- `codenames_solvers/`: the package.
  - `naive/`: main word-vector solvers (`NaiveSpymaster`, `NaiveOperative`, `UnifiedDuetPlayer` for Duet).
  - `models/`: language model (gensim `KeyedVectors`) identifiers, loading and caching. `MODEL_NAME` / `IS_STEMMED` env vars pick the default model.
  - `gpt/`: OpenAI-based players (optional `gpt` extra). Prompts live in `gpt/prompts.json`.
  - `cli/`: human-in-the-terminal players.
  - `sna/`, `olympic/`: experimental solvers. Excluded from pylint (and `olympic/` from mypy).
  - `utils/`: shared helpers (`algebra.py`, logging, files).
- `tests/`: pytest suite. `tests/resources/small_model.csv` is a tiny vector model used instead of real language models.
- `playground/`: runnable examples and scratch scripts (not linted by mypy).
- `videos/`: manim explanation video (`video` dependency group).
- `etc/`: data preparation and old/experimental code.

## Setup

```sh
just install-dev   # uv sync --all-extras + pre-commit install
```

Default dependency groups are `test`, `lint` and `dev`. The `video` group is opt-in (`just install-video`).
Recipes run tools through `uv run --no-sync`, so no activated venv is needed, but `.venv` must already be synced.

## Commands

| Task                      | Command                    |
|---------------------------|----------------------------|
| List recipes              | `just`                     |
| Run all tests             | `just test`                |
| Skip slow tests           | `just test-fast`           |
| Coverage                  | `just cover-xml`           |
| Auto-format               | `just format`              |
| Full lint (pre-commit + pylint) | `just lint`          |
| Single checks             | `just check-ruff`, `check-black`, `check-isort`, `check-mypy` (dmypy), `check-pylint` |
| Lock / verify lock        | `just lock`, `just lock-check` |
| Build                     | `uv build`                 |

Before finishing a change, run `just format`, the `check-*` recipes, `just check-pylint` (must stay at 10/10) and `just test`.

## Conventions

- Line length 120 (black, pylint). Imports sorted by isort with the black profile.
- Type-hint new code; mypy must pass on `codenames_solvers/`.
- Tests must not download or load real language models: mock `KeyedVectors` loading with `tests/resources/small_model.csv` (see `tests/test_naive_flow.py`). Mark long-running tests with `@pytest.mark.slow`.
- Never call the OpenAI API in tests.
- After changing dependencies in `pyproject.toml`, run `just lock` and commit `uv.lock` (pre-commit and CI run `uv lock --check`).
- Commit messages start with an emoji followed by a short imperative summary (e.g. `🔨 Replace Makefile with justfile`).

## CI

GitHub Actions (`.github/workflows/pipeline.yml`) runs ruff, black, isort, mypy, pylint and tests with coverage (uploaded to Codecov) on every push.
`astral-sh/setup-uv` publishes no floating major tags, so pin it to a full version (e.g. `@v10.4.2`).
