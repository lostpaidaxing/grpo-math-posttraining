"""Strict integer grading and conservative symbolic answer extraction."""

import re


_INTEGER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d{1,100})", re.ASCII)
_BOX_HEAD = re.compile(r"\\(?:boxed|fbox)\s*\{")
_FINAL = re.compile(r"(?im)^[\s>*#]*(?:final\s+answer|answer|答案)\s*[:：]\s*(\S[^\r\n]*)")


def box_contents(text):
    boxes = []
    for match in _BOX_HEAD.finditer(text):
        start = match.end()
        depth = 1
        for index in range(start, len(text)):
            if index and text[index - 1] == "\\":
                continue
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    boxes.append(text[start:index].strip())
                    break
    return boxes


def integer(text):
    value = str(text).strip().strip("$*").strip().replace("−", "-")
    if _INTEGER.fullmatch(value) and len(value) <= 100:
        return str(int(value.replace(",", "")))
    return None


def final_answer(text, allow_bare=False):
    text = text.rsplit("</think>", 1)[-1].strip()
    boxes = box_contents(text)
    explicit = _FINAL.findall(text)
    if boxes and len(set(boxes)) == 1:
        return boxes[-1]
    if boxes:
        return None
    if explicit:
        return explicit[-1].strip().rstrip(".")
    if allow_bare:
        lines = text.splitlines()
        if lines and integer(lines[-1]) is not None:
            return lines[-1]
    return None


def dapo_final_line(text, truncated=False):
    """Return (canonical integer, status) for the English DAPO rollout template."""
    if re.search(r"(?im)^\s*(?:problem|question)(?:\s+\d+)?\s*:", text):
        return None, "new_problem"
    lines = text.strip().splitlines()
    marker = re.compile(r"Answer:[ \t]*(.*)", re.ASCII | re.I)
    last = marker.fullmatch(lines[-1].strip()) if lines else None
    if not last:
        return None, "missing_final_line"
    value = last[1].replace("−", "-")
    if not _INTEGER.fullmatch(value) or len(value) > 100:
        return None, "invalid_integer"
    result = integer(value)
    if truncated and not text[-1:].isspace():
        return None, "possibly_cut_integer"
    other = re.findall(r"(?im)^[ \t]*(?:final[ \t]+)?answer:[ \t]*([^\r\n]*)", text)
    if any(integer(candidate) != result for candidate in other + box_contents(text)):
        return None, "conflict"
    return result, "parsed"
