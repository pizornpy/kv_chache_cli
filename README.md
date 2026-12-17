# kv-cache-planner

`kvcp` estimates, for a Hugging Face model on a given GPU, the per-GPU weight memory, the KV cache
size per token and per sequence, how many concurrent sequences fit, and recommended vLLM settings.

> Work in progress. See [docs/design.md](docs/design.md) for the modelling decisions.

## Development

```bash
uv sync            # create .venv with Python 3.12 and install dependencies
uv run kvcp --help
uv run pytest
uv run ruff check && uv run ruff format --check
```
