"""Conservative English sentence segmentation with exact source offsets."""
from __future__ import annotations
from dataclasses import dataclass
import re

@dataclass(frozen=True)
class SentenceSpan:
    start: int
    end: int
    text: str

_ABBREVIATIONS = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc",
    "e.g", "i.e", "u.s", "u.k", "u.n", "a.m", "p.m", "ph.d",
    "inc", "ltd", "co", "corp", "no", "fig", "approx", "dept",
    "est", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep",
    "sept", "oct", "nov", "dec",
})
_CLOSERS = frozenset('"\'”’»)]}')
_OPENERS = frozenset('"\'“‘«([')

def _previous_token(text: str, end: int) -> str:
    match = re.search(r"([A-Za-z](?:[A-Za-z.]*)?)$", text[:end])
    return match.group(1).casefold().rstrip(".") if match else ""

def _is_abbreviation(text: str, index: int) -> bool:
    token = _previous_token(text, index)
    if not token:
        return False
    if token in {"a.m", "p.m"}:
        following = _next_nonspace(text, index + 1)
        return following >= len(text) or not text[following].isupper()
    return token in _ABBREVIATIONS or (len(token) == 1 and token.isalpha())

def _next_nonspace(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    return index

def segment_sentences(text: str) -> tuple[SentenceSpan, ...]:
    """Return trimmed sentence slices with exact original [start, end) offsets."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text.strip():
        return ()
    spans = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char not in ".!?":
            index += 1
            continue
        terminal_end = index + 1
        if char == ".":
            if index > 0 and index + 1 < length and text[index - 1].isdigit() and text[index + 1].isdigit():
                index += 1
                continue
            if index + 1 < length and text[index + 1] == ".":
                while terminal_end < length and text[terminal_end] == ".":
                    terminal_end += 1
                if terminal_end - index < 3:
                    index = terminal_end
                    continue
            if _is_abbreviation(text, index):
                index += 1
                continue
        else:
            while terminal_end < length and text[terminal_end] in "!?":
                terminal_end += 1
        after = terminal_end
        while after < length and text[after] in _CLOSERS:
            after += 1
        next_index = _next_nonspace(text, after)
        if next_index < length:
            if next_index == after or not (
                text[next_index].isupper() or text[next_index].isdigit()
                or text[next_index] in _OPENERS
            ):
                index = terminal_end
                continue
        raw_start = start
        while raw_start < after and text[raw_start].isspace():
            raw_start += 1
        raw_end = after
        while raw_end > raw_start and text[raw_end - 1].isspace():
            raw_end -= 1
        if raw_end > raw_start:
            spans.append(SentenceSpan(raw_start, raw_end, text[raw_start:raw_end]))
        start = next_index
        index = next_index
    raw_start = start
    while raw_start < length and text[raw_start].isspace():
        raw_start += 1
    raw_end = length
    while raw_end > raw_start and text[raw_end - 1].isspace():
        raw_end -= 1
    if raw_end > raw_start:
        spans.append(SentenceSpan(raw_start, raw_end, text[raw_start:raw_end]))
    previous_end = -1
    for span in spans:
        if span.start < previous_end or text[span.start:span.end] != span.text:
            raise ValueError("sentence segmentation failed exact source-span validation")
        previous_end = span.end
    return tuple(spans)
