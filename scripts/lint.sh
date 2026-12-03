#!/usr/bin/env bash
#
# Run linters
#
set -x
uv lock --check
uv run ty check python
uv run ty check tests
uv run ty check performance
uv run ruff check --fix
uv run ruff format python/