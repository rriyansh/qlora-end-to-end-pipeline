"""Strict source schema shared by generation and cleaning."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Difficulty = Literal["easy", "medium", "hard"]
RecordId = Annotated[str, StringConstraints(min_length=1, max_length=96)]
Category = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,63}$")]
Prompt = Annotated[str, StringConstraints(min_length=1, max_length=65_536)]


def estimate_tokens(*texts: str) -> int:
    """Estimate text length for filtering; this is not model tokenization."""
    size = sum(len(value.encode("utf-8")) for value in texts) + max(0, len(texts) - 1)
    return max(1, (size + 3) // 4)


class Example(BaseModel):
    """A single supervised example before chat formatting."""

    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    id: RecordId
    category: Category
    difficulty: Difficulty
    system_prompt: Prompt
    instruction: Prompt
    input_context: Prompt
    expected_output: Prompt
    token_estimate: Annotated[int, Field(gt=0, le=100_000)]
