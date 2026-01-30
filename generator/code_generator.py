from llm.qwen import generate_code


def generate_model_code(
    user_prompt: str,
    input_dim: int,
    task: str
) -> str:
    """
    Generate PyTorch model code using Qwen (via Ollama).

    Enforces:
    - class Model(torch.nn.Module)
    - dynamic input_dim
    - correct output_dim based on task
    """

    if not user_prompt or not isinstance(user_prompt, str):
        raise ValueError("Invalid user prompt")

    if input_dim <= 0:
        raise ValueError("input_dim must be > 0")

    if task not in {"regression", "classification"}:
        raise ValueError("Unsupported task type")

    # ----------------------------
    # OUTPUT DIMENSION
    # ----------------------------
    # Regression → 1 output
    # Classification → binary by default (can be extended later)
    output_dim = 1 if task == "regression" else 2

    # ----------------------------
    # CALL QWEN (OLLAMA)
    # ----------------------------
    code = generate_code(
        prompt=user_prompt,
        input_dim=input_dim,
        output_dim=output_dim,
        model="qwen3:8b"  # change if needed
    )

    # ----------------------------
    # HARD CONTRACT VALIDATION
    # ----------------------------
    if "class Model" not in code:
        raise ValueError("Generated code missing `class Model`")

    if "def forward" not in code:
        raise ValueError("Generated code missing `forward` method")

    if f"input_dim = {input_dim}" not in code:
        raise ValueError("Generated code does not define correct input_dim")

    if "torch" not in code or "nn." not in code:
        raise ValueError("Generated code does not appear to use PyTorch")

    return code