import ollama


def generate_code(
    prompt: str,
    input_dim: int,
    output_dim: int,
    model: str = "qwen3:8b"
) -> str:
    """
    Generate PyTorch model code using local Ollama (Qwen).

    MUST return ONLY valid Python code.
    MUST define class Model(torch.nn.Module).
    """

    system_prompt = f"""
You MUST output ONLY valid Python code.

MANDATORY RULES:
1. Use PyTorch
2. Import torch and torch.nn
3. Define class Model(torch.nn.Module)
4. Class name MUST be exactly Model
5. For TABULAR data only
6. Define input_dim = {input_dim} inside __init__
7. Use input_dim in nn.Linear layers
8. output_dim = {output_dim}
9. Implement forward(self, x)
10. NO markdown
11. NO explanations
12. NO comments
13. NO print statements
14. NO file I/O
15. NO external imports
16. NO extra text
"""

    response = ollama.generate(
        model=model,
        prompt=system_prompt + "\nUSER REQUEST:\n" + prompt,
        options={
            "temperature": 0.1,
            "top_p": 0.9
        }
    )

    code = response.get("response", "").strip()

    if not code:
        raise RuntimeError("Ollama returned empty response")

    return code