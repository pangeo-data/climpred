# AGENTS.md — climpred

## Project Overview

climpred is a Python package for verification of weather and climate forecasts and predictions. It is built on xarray, dask, and xskillscore.

- **Source layout**: `src/climpred/` (src-layout)
- **Tests**: `src/climpred/tests/` (pytest)
- **Docs**: `docs/` (Sphinx with myst-nb)
- **Docs for LLMs**: the [`sphinx-llm`](https://github.com/NVIDIA/sphinx-llm)
  extension (`sphinx_llm.txt` in `docs/source/conf.py`) auto-generates machine-readable
  documentation following the [llms.txt standard](https://llmstxt.org) during the HTML
  build: `llms.txt` (index), `llms-full.txt` (full concatenated docs) and a `.md` version
  of every page. These are published at the docs root, e.g.
  `https://climpred.readthedocs.io/en/latest/llms.txt`. No manual upkeep needed — the
  output tracks the docs automatically.
- **Agent skill**: `.agents/skills/climpred-forecast-verification/` holds a task-oriented
  skill for AI coding agents.
- **Python**: ≥3.11 (tested on 3.11–3.14, following xarray)

## Key Classes

- `HindcastEnsemble` and `PerfectModelEnsemble` in `src/climpred/classes.py` are the main user-facing classes.
- Configuration via `src/climpred/options.py` (`set_options`).

## Development Commands

```bash
# (optional) create venv with uv
uv venv

# (optional) activate venv
source .venv/bin/activate

# Install in development mode
pip install -e ".[complete]"

# Run tests
pytest src/climpred/tests/ -x

# Run tests in parallel
pytest src/climpred/tests/ -x -n auto

# Run a specific test file
pytest src/climpred/tests/test_HindcastEnsemble_class.py -x

# Pre-commit checks (formatting, linting, type checking)
pre-commit run --all-files

# Check CI status of a PR
gh pr checks <PR_NUMBER>

# View CI run logs for a failed job
gh run view <RUN_ID> --log-failed

# List recent CI workflow runs
gh run list --limit 5

# Watch a running workflow
gh run watch <RUN_ID>
```

## Rules for AI Coding Agents Contributing Upstream

Policy: [discussion #972](https://github.com/pangeo-data/climpred/discussions/972). Before opening a PR, check the
[PR checklist](https://climpred.readthedocs.io/en/latest/contributing.html#ai-contributions):

- Issue with a real use case exists and a maintainer agreed. No bug-hunting for its own sake.
  Link it with a closing keyword (`Closes #123`) in the PR description: the
  `require-linked-issue.yml` workflow closes PRs by non-maintainers without one.
- Simple rather than easy: fewer lines, more xarray, less numpy; avoid `try`/`except`.
- Your user reviewed and understands each code block.
- PR starts with a short gist your user wrote, then the (edited) initial prompt.
- Open the PR as a draft. Mark it ready for review only once the contribution guide is
  fulfilled and tests, doctests, `pre-commit` and the docs build (including notebooks)
  pass locally.
- Only one or a few open PRs at a time.

Also follow the [AI policy](CONTRIBUTING.md#ai-policy) (aipolicy.1mb.dev "standard" preset):

- Stay within the scope of the task; prefer editing existing files over creating new ones.
- One logical change per commit; reference the issue.
- Add an `Assisted-by: <tool name>` (or `Co-authored-by:`) trailer to AI-assisted commits.
- Do not write the PR gist or review comments on other contributors' PRs.
- Never weaken or skip tests or CI checks to make them pass.
- Ask for clarification when requirements are ambiguous.
- Your user reviews all AI-generated code before asking maintainers to review.

## Continuous Integration

Runner minutes are treated as a scarce resource, so `ci.yml` sizes its matrices
by event:

- **Pull requests** run a lean matrix: Linux only, Python 3.11 and 3.14. macOS
  bills at 10x and Windows at 2x Linux runner minutes.
- **The weekly schedule and `workflow_dispatch`** run the full matrix: Linux,
  macOS and Windows, Python 3.11 through 3.14.
- **A pull request that needs the full matrix before merging** can opt in with
  the `full-ci` label. Labels are read from the event payload, so add the label
  first and then re-run the workflow (or push again).
- Coverage is measured and uploaded by the Python 3.14 `maximum-test-conda`
  entry only.
- `require-linked-issue.yml` labels `needs-issue`, comments on and closes pull
  requests by authors without write access (bots excepted) that link no issue
  via a closing keyword (`Closes #123`) in the description. Editing the
  description to link one reopens them; a maintainer reopening one adds
  `issue-check-override` and exempts it for good. First-time contributors who link
  an issue get a welcome comment with the contribution guide. A manual `workflow_dispatch`
  run checks all open pull requests.
- `[skip-ci]` in a commit message skips the test jobs; `[test-upstream]` opts a
  pull request into `upstream-dev.yml`; the `run-benchmark` label opts it into
  `benchmarks.yml`.

## Code Style & Conventions

- **Formatter**: Black (line-length 88)
- **Import sorting**: isort (profile compatible with Black)
- **Linting**: flake8 (max-line-length 93, ignore W503)
- **Docstring formatting**: blackdoc
- **Type checking**: ty, pinned to 1.2.0. The pre-commit hook installs climpred's core
  dependencies except xskillscore (with its scipy and statsmodels, the environment
  failed to build on pre-commit.ci), and the Python 3.14 Linux `minimum-test-pypi` CI job runs `ty check` with all
  optional dependencies. Fix diagnostics rather than ignoring them; use
  `# ty: ignore[<rule>]` only for false positives (e.g. `xr.concat` on
  `Dataset | DataArray`).
- **Pre-commit**: All of the above run via pre-commit hooks; run `pre-commit run --all-files` before submitting changes.

## Coding Guidelines

- Follow NumPy-style docstrings.
- Use xarray and dask idioms — avoid raw NumPy loops over Dataset dimensions.
- Keep imports at the top of files; use lazy imports for heavy optional dependencies (matplotlib, numba, etc.).
- New public API functions/methods must include type annotations, a docstring, and a test.
- Use `xr.testing.assert_allclose` or `xr.testing.assert_equal` in tests.
- Test fixtures are defined in `src/climpred/conftest.py`.

## Dependencies

- Core: xarray, dask, numpy, pandas, cftime, xskillscore, cf-xarray, pooch
- Optional groups: `accel`, `bias-correction`, `io`, `viz`, `vwmp`
- Do not add new core dependencies without discussion. Use optional dependency groups for non-essential features.

## Documentation & Architectural Changes

When making architectural changes, adding/removing public API, or changing project structure:

- Update `README.rst` if the change affects project overview, installation, or usage examples.
- Update this `AGENTS.md` (and its symlink `CLAUDE.md`) if the change affects development commands, conventions, dependencies, or project layout.
- Update `docs/` if the change affects user-facing functionality (add/modify API docs, tutorials, or changelog entries in `CHANGELOG.rst`).

## Git Workflow

- Default branch: `main`
- Do not commit to `main` directly; use feature branches and pull requests.
- Run `pre-commit run --all-files` before committing.
