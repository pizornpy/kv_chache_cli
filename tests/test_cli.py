from typer.testing import CliRunner

from kvcp import VLLM_REFERENCE_VERSION, __version__
from kvcp.cli import app

runner = CliRunner()


def test_version_shows_tool_and_vllm_reference() -> None:
    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert __version__ in result.output
    assert VLLM_REFERENCE_VERSION in result.output


def test_no_args_prints_help() -> None:
    result = runner.invoke(app, [])

    assert "Usage" in result.output
