"""Fixed sibling layout. Only the launcher selects the toolbox, via this checkout's path."""
import os
from pathlib import Path

LAB = Path(__file__).absolute().parent
SAMTOOLKIT_ROOT = LAB.parent / "sam-toolkit-mcp"
WORKSPACE = SAMTOOLKIT_ROOT / "examples"
PYTHON = LAB / ".venv/bin/python"
SAMTOOLKIT_PYTHON = SAMTOOLKIT_ROOT / ".venv/bin/python"
SAMTOOLKIT_SERVER = SAMTOOLKIT_ROOT / "server.py"
PYTHON_FRAMEWORK = Path("/Library/Frameworks/Python.framework/Versions/3.12")
FRAMEWORK_PYTHON = PYTHON_FRAMEWORK / "bin/python3.12"
AGENT_RUN_LOG = LAB / "results/agent_runs_5b.jsonl"


def literal(path: Path) -> str:
    """Seatbelt string literal for canonical absolute paths, including spaces."""
    text = str(path)
    if not path.is_absolute() or ".." in path.parts or not text.isprintable() or '"' in text or "\\" in text:
        raise ValueError("unsupported sandbox path")
    return f'"{text}"'


def canonical(path: Path, *, directory=False) -> None:
    literal(path)
    if path.resolve(strict=True) != path or not (path.is_dir() if directory else path.is_file()):
        raise ValueError("unexpected symlink or file type in installation")


def interpreter(path: Path) -> None:
    canonical(path.parent, directory=True)
    if path.resolve(strict=True) != FRAMEWORK_PYTHON or not os.access(path, os.X_OK):
        raise ValueError("expected python.org Python 3.12")


def validate_installation() -> None:
    if LAB.name != "langchain-harness-lab":
        raise ValueError("unexpected harness directory")
    for folder in (WORKSPACE, LAB / "results"):
        canonical(folder, directory=True)
    for script in (SAMTOOLKIT_SERVER, LAB / "supervisor_5b.py", LAB / "agent_5b.py",
                   LAB / "agent_probe_5c.py", LAB / "search_lab/wiki_worker.py"):
        canonical(script)
    for path in (AGENT_RUN_LOG, LAB / "results/supervisor_5b.jsonl", LAB / "results/wiki_rate_state.json"):
        if path.is_symlink() or path.exists():
            canonical(path)
    for python in (PYTHON, SAMTOOLKIT_PYTHON):
        interpreter(python)
