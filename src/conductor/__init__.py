"""Conductor - A CLI tool for defining and running multi-agent workflows.

Conductor enables orchestration of multi-agent workflows defined in YAML.
It supports conditional routing, loop-back patterns, human-in-the-loop gates,
and integrates with the GitHub Copilot SDK.

Example:
    Run a workflow from the command line::

        $ conductor run workflow.yaml --input question="What is Python?"

    Or use the library programmatically::

        from conductor.config.loader import load_config
        from conductor.engine.workflow import WorkflowEngine
        from conductor.providers.factory import create_provider

        config = load_config("workflow.yaml")
        provider = await create_provider("copilot")
        engine = WorkflowEngine(config, provider)
        result = await engine.run({"question": "What is Python?"})

Modules:
    config: Configuration loading, schema validation, and environment variable resolution.
    engine: Workflow execution engine, context management, routing, and limits.
    executor: Agent execution, template rendering, and output validation.
    providers: SDK provider abstraction and implementations.
    gates: Human-in-the-loop gate handling.
    cli: Command-line interface commands.
    exceptions: Custom exception hierarchy.
"""

# Enable Python's ``faulthandler`` as early as possible — before any other
# conductor import — so a native crash (segfault, abort, fatal Python error)
# anywhere in the process dumps a traceback to the original stderr stream.
# This is the earliest module imported by both ``python -m conductor`` (via
# ``conductor.__main__``) and the installed ``conductor`` console script
# (``conductor.cli.app:app`` in ``pyproject.toml``), so this single hook
# covers every launch path.
#
# In ``--web-bg`` mode the parent redirects the child's stderr to a log file
# at Popen time (see ``conductor.cli.bg_runner``), so ``sys.__stderr__``
# below already points at that file and the crash trace survives. See
# issue #116 for context.
import sys as _sys

try:
    import faulthandler as _faulthandler

    if _sys.__stderr__ is not None:
        _faulthandler.enable(file=_sys.__stderr__, all_threads=True)
except Exception:  # noqa: BLE001 - diagnostics must never break startup
    pass

from importlib.metadata import version as _pkg_version

__version__ = _pkg_version("conductor-cli")

__all__ = ["__version__"]
