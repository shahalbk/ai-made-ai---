# generator/sanitizer.py

FORBIDDEN_PATTERNS = [
    # File system / OS access
    "import os",
    "import sys",
    "open(",
    "pathlib",
    "shutil",

    # Code execution / reflection
    "eval(",
    "exec(",
    "__import__",
    "globals(",
    "locals(",

    # Subprocess / shell
    "subprocess",
    "Popen(",
    "system(",

    # Networking
    "socket",
    "requests",
    "urllib",
    "http",

    # Serialization attacks
    "pickle",
    "dill",

    # GPU / device hijacking
    "torch.cuda.set_device",

    # Dangerous Python features
    "compile(",
    "input(",
    "exit(",
    "quit("
]


REQUIRED_PATTERNS = [
    "class Model",
    "def forward",
    "torch",
    "nn."
]


def is_safe_code(code: str) -> bool:
    """
    Validates that generated code is safe to execute.

    Returns True if code is safe, False otherwise.
    """

    if not code or not isinstance(code, str):
        return False

    lowered = code.lower()

    # ----------------------------
    # FORBIDDEN CHECK
    # ----------------------------
    for pattern in FORBIDDEN_PATTERNS:
        if pattern.lower() in lowered:
            return False

    # ----------------------------
    # REQUIRED STRUCTURE CHECK
    # ----------------------------
    for pattern in REQUIRED_PATTERNS:
        if pattern not in code:
            return False

    return True