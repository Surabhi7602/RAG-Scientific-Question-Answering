"""Versioned prompt template. Change PROMPT_VERSION whenever the wording changes, so saved answers
from different prompts are never mixed (it is part of the answers file name).

Chunks are labelled C1..Ck in ranking order; the model answers in JSON and cites labels, which
parse.py maps back to chunk ids. The answer rules follow the forms of QASPER's gold answers:
short spans, "Yes"/"No" for yes/no questions and "Unanswerable" when the evidence is missing.
"""
from rag.schema import Chunk

PROMPT_VERSION = "v1"

TEMPLATE = """You are answering a question about a scientific paper using only the excerpts below.

Excerpts:
{excerpts}

Question: {question}

Rules:
- Use only the excerpts. Keep the answer short: copy a phrase from the excerpts when possible, otherwise use at most two sentences.
- If it is a yes/no question, answer exactly "Yes" or "No".
- If the excerpts do not contain the answer, answer exactly "Unanswerable" and cite nothing.
- Cite the labels of the excerpts that support your answer.

Reply with only a JSON object, for example:
{{"answer": "the answer", "citations": ["C1"]}}"""


def label(i: int) -> str:
    """Label of the i-th chunk, counting from 0."""
    return f"C{i + 1}"


def _header(c: Chunk) -> str:
    if c.kind == "float":
        return "table or figure caption"
    return f"section: {c.section_path}" if c.section_path else "paragraph"


def excerpt_text(text: str, max_words: int) -> tuple[str, bool]:
    words = text.split()
    if len(words) <= max_words:
        return text, False
    return " ".join(words[:max_words]) + " ...", True


def build_prompt(question: str, chunks: list[Chunk], max_chunk_words: int = 400) -> tuple[str, int]:
    """The prompt and how many chunks were cut to max_chunk_words (keeps it in the context window)."""
    parts, truncated = [], 0
    for i, c in enumerate(chunks):
        text, cut = excerpt_text(c.text, max_chunk_words)
        truncated += cut
        parts.append(f"[{label(i)}] ({_header(c)})\n{text}")
    return TEMPLATE.format(excerpts="\n\n".join(parts), question=question), truncated
