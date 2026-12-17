"""kvcp: KV cache and GPU memory planner for vLLM deployments."""

from importlib.metadata import version

# Read the version from the installed package metadata so pyproject.toml stays the single source.
__version__ = version("kv-cache-planner")

# vLLM release whose memory model (profiling, block sizes, attention backends) the formulas follow.
# TODO(phase 0): set to the version used for hardware validation.
VLLM_REFERENCE_VERSION = "TBD"
