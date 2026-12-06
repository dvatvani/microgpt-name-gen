# Project tasks (in-situ commands; see https://just.systems/)

set shell := ["bash", "-euc"]

[private]
default:
  @just --list

run *args:
    uv run microgpt-name-gen {{args}}

# Synchronize dependencies from lockfile
sync:
    uv sync

# Install dev dependencies and pre-commit hooks
install: sync
    uv run pre-commit install

# Run tests
test: sync
    uv run pytest -v

# Run code quality tools.
check:
    @echo "Checking uv lock file consistency with 'pyproject.toml'"
    @uv lock --check
    @echo "Linting, formatting and type-checking code"
    @uv run pre-commit run --all-files --show-diff-on-failure

# Bump the version, update CHANGELOG.md, then tag and push a release (args are passed to `cz bump`)
release *args:
    uv run cz bump {{args}}
    git push --follow-tags

# Pull in the latest changes from the copier template and re-lock dependencies
update-template:
    uvx copier@latest update --defaults
    uv lock
