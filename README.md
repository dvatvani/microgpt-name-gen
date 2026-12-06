# microgpt-name-gen

A small MicroGPT-based name generator. This project is mostly based on Andrej Karpathy's [microGPT gist](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95). The main changes are the addition of a nice CLI interface to the program.

[![Copier](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/copier-org/copier/master/img/badge/badge-grayscale-inverted-border-orange.json)](https://github.com/copier-org/copier)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)

## Quickstart

### 1. Install `uv`

This project uses [uv](https://github.com/astral-sh/uv) as package manager.
Installation instructions are [here](https://docs.astral.sh/uv/getting-started/installation/).
It's recommended to install the latest version from [github releases](https://github.com/astral-sh/uv/releases).


Linux/MacOS (bash):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (powershell):
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

If you have already installed `uv`, please ensure you're using the latest version by running `uv self update`.

### 2. Install [`just`](https://just.systems/)

`just` runs the project's tasks (see the `justfile`). Install it with your system package manager (e.g. `brew install just`) or via `uv`:

```bash
uv tool install rust-just
```

### 3. Clone repository

```bash
git clone https://github.com/dvatvani/microgpt-name-gen
cd microgpt-name-gen
```

### 4. Run initial setup

```bash
just install
```

Congratulations! You're now ready to use your new project :sparkles:

### 5. Run the CLI

```bash
uv run microgpt-name-gen --help
```

## Justfile commands

Run tasks with `just <recipe>`. All commands are defined in-place in `justfile`.

- `install` — Run `sync` and install pre-commit hooks.
- `check` — Check code format and lint with [ruff](https://github.com/astral-sh/ruff) and [ty](https://github.com/astral-sh/ty) for type checking.
- `sync` — Synchronize dependencies with `uv sync`.
- `test` — Run the test suite with pytest.
- `release` — Bump the version, update `CHANGELOG.md` and tag the release with [Commitizen](https://commitizen-tools.github.io/commitizen/) based on the Conventional Commits since the last release, then push the commit and tag.
- `update-template` — Pull in the latest changes from the copier template this project was generated from, then re-lock dependencies.

## Continuous integration

A GitHub Actions workflow (`.github/workflows/ci.yaml`) runs on every pull request update and on every push to `main`. It runs `just check` (the same pre-commit hooks as locally: ruff formatting and linting, ty type checking and file hygiene checks) and the test suite with pytest. It installs dependencies with `uv sync --locked`, so remember to commit `uv.lock`.

## Dependency updates

[Dependabot](https://docs.github.com/en/code-security/dependabot) (`.github/dependabot.yml`) checks weekly for updates to Python dependencies (`uv.lock`), GitHub Actions and pre-commit hooks, opening one grouped PR per ecosystem.
