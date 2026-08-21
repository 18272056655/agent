"""CoreCoder - Minimal AI coding agent inspired by Claude Code's architecture."""

__version__ = "0.4.0"

from corecoder.agent import Agent
from corecoder.llm import LLM
from corecoder.config import Config
from corecoder.tools import ALL_TOOLS
from corecoder.orchestrator import Orchestrator
from corecoder.router import route
from corecoder.personas import PERSONAS

__all__ = [
    "Agent",
    "LLM",
    "Config",
    "ALL_TOOLS",
    "Orchestrator",
    "route",
    "PERSONAS",
    "__version__",
]
