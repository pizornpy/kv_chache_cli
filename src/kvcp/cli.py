"""Command-line entry point. Parses arguments and delegates; no business logic lives here."""

import typer

from kvcp import VLLM_REFERENCE_VERSION, __version__

app = typer.Typer(
    help="Plan GPU memory, KV cache and vLLM settings for a Hugging Face model.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """kvcp: KV cache planner for vLLM."""


@app.command()
def version() -> None:
    """Show the kvcp version and the vLLM version the formulas target."""
    typer.echo(f"kvcp {__version__} (vLLM reference: {VLLM_REFERENCE_VERSION})")
