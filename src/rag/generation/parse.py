"""Parse the model's reply into an answer and the chunk ids it cites.

The prompt asks for {"answer": ..., "citations": ["C1", ...]}. Replies wrapped in a ```json fence
or surrounded by other text are still read; a reply with no JSON at all is kept as the answer, and
any [C#] labels in it count as citations. Labels outside C1..Ck are dropped. An "Unanswerable"
answer cites nothing, matching QASPER's gold (unanswerable questions have no evidence).
Answers often quote LaTeX from the paper (e.g. "$\\kappa$"), whose single backslashes are not
valid JSON escapes; if a reply fails to parse, it is read again with those backslashes kept literally.
"""
import json
import re

_JSON = re.compile(r"\{.*\}", re.DOTALL)
_NUMBER = re.compile(r"\d+")
_INLINE_LABEL = re.compile(r"\[\s*C(\d+)\s*\]")
# A backslash that escapes a quote or another backslash is kept; any other one is doubled, so
# LaTeX such as \kappa or \mathcal reaches the answer as written.
_LOOSE_BACKSLASH = re.compile(r'\\(["\\])|\\')


def _load_json(text: str):
    for candidate in (text, _LOOSE_BACKSLASH.sub(lambda m: m.group(0) if m.group(1) else "\\\\", text)):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def _labels_to_ids(labels: list, chunk_ids: list[str]) -> list[str]:
    cited: list[str] = []
    for lab in labels:
        m = _NUMBER.search(str(lab))
        if m and 1 <= int(m.group()) <= len(chunk_ids) and chunk_ids[int(m.group()) - 1] not in cited:
            cited.append(chunk_ids[int(m.group()) - 1])
    return cited


def parse_response(text: str, chunk_ids: list[str]) -> tuple[str, list[str], bool]:
    """(answer, cited chunk ids in citation order, whether the reply was valid JSON)."""
    m = _JSON.search(text)
    data = _load_json(m.group()) if m else None
    if isinstance(data, dict) and "answer" in data:
        answer = str(data["answer"]).strip()
        labels = data.get("citations") or []
        cited = _labels_to_ids(labels if isinstance(labels, list) else [labels], chunk_ids)
        parsed = True
    else:
        answer = re.sub(r"\s*" + _INLINE_LABEL.pattern, "", text).strip()
        cited = _labels_to_ids(_INLINE_LABEL.findall(text), chunk_ids)
        parsed = False
    if answer.strip(" .").lower() == "unanswerable":
        answer, cited = "Unanswerable", []
    return answer, cited, parsed
