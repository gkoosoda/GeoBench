import math
import re

_MARKER = re.compile(r"FINAL_ANSWER\s*:\s*")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_FENCE = re.compile(r"(\x60{3,}|~{3,})(.*)")


def extract_final_answer(response: str | None) -> float | None:
    """Ищет единственную итоговую строку, в том числе внутри блока Markdown."""
    if not response:
        return None
    lines = [line.strip() for line in response.splitlines() if line.strip()]
    if not lines:
        return None

    # Закрывающая граница блока не является частью ответа.
    fence = None
    last = len(lines) - 1
    for index, line in enumerate(lines):
        match = _FENCE.fullmatch(line)
        if not match:
            continue
        delimiter, info = match.groups()
        if fence is None:
            fence = delimiter
        elif not info and delimiter.startswith(fence):
            fence = None
            if index == last:
                last -= 1
    if fence or any(_MARKER.match(line) for line in lines[:last]):
        return None

    marker = _MARKER.match(lines[last])
    if not marker:
        return None
    number = lines[last][marker.end():]
    if not _NUMBER.fullmatch(number):
        return None
    value = float(number)
    return value if math.isfinite(value) else None
