"""
Shared robust JSON extraction for LLM responses.

Single source of truth for parsing model output into a dict — used by the
agents, the simulation report assembly, and the seed-build scripts. Handles
markdown fences, surrounding prose, unescaped control characters inside
strings, bracket mismatches, and a series of last-resort repair passes.
"""

from __future__ import annotations

import json
import re


def _fix_bracket_mismatches(s: str) -> str:
    """
    Scan the string and correct any closing bracket that doesn't match its
    most-recent unclosed opener. Skips characters inside string literals.
    Handles LLM errors like opening with `{` but closing with `]`.
    """
    out: list[str] = []
    stack: list[str] = []  # tracks opener chars
    in_string = False
    escape_next = False
    for ch in s:
        if escape_next:
            out.append(ch)
            escape_next = False
            continue
        if ch == '\\' and in_string:
            out.append(ch)
            escape_next = True
            continue
        if ch == '"':
            out.append(ch)
            in_string = not in_string
            continue
        if in_string:
            out.append(ch)
            continue
        if ch in '{[':
            stack.append(ch)
            out.append(ch)
        elif ch in '}]':
            if stack:
                opener = stack.pop()
                expected_closer = '}' if opener == '{' else ']'
                out.append(expected_closer)
            else:
                # Spurious closer with no matching opener — drop it.
                continue
        else:
            out.append(ch)
    return "".join(out)


def parse_llm_json(raw: str) -> dict:
    raw = raw.strip()
    if "```" in raw:
        parts = raw.split("```")
        for part in parts[1::2]:
            candidate = part.strip()
            if candidate.startswith("json"):
                candidate = candidate[4:].strip()
            if candidate.startswith("{"):
                raw = candidate
                break
    match = re.search(r'\{[\s\S]*\}', raw)
    if match:
        raw = match.group(0)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Repair unescaped control characters inside string values
    repaired = []
    in_string = False
    escape_next = False
    for ch in raw:
        if escape_next:
            repaired.append(ch)
            escape_next = False
        elif ch == '\\':
            repaired.append(ch)
            escape_next = True
        elif ch == '"':
            repaired.append(ch)
            in_string = not in_string
        elif in_string and ch == '\n':
            repaired.append('\\n')
        elif in_string and ch == '\r':
            repaired.append('\\r')
        elif in_string and ch == '\t':
            repaired.append('\\t')
        else:
            repaired.append(ch)
    repaired_str = "".join(repaired)
    try:
        return json.loads(repaired_str)
    except json.JSONDecodeError:
        pass
    # Try a series of repair passes, retrying parse after each. Some repairs
    # (notably single-quote -> double-quote) can corrupt valid JSON containing
    # apostrophes inside strings — so apply them only if needed, and bail at
    # the first successful parse.
    candidate = _fix_bracket_mismatches(repaired_str)
    repair_passes = [
        # 1. Strip trailing commas before } or ]
        lambda s: re.sub(r',(\s*[}\]])', r'\1', s),
        # 2. JS-style literals that aren't valid JSON
        lambda s: re.sub(r'\b(undefined|NaN|Infinity|\+Infinity|-Infinity)\b', 'null', s),
        # 3. Bare-word values: `"age": unknown` -> `"age": null`. Match value
        #    position only (after a colon), exclude true/false/null.
        lambda s: re.sub(
            r':\s*(?!true\b|false\b|null\b)([A-Za-z_][A-Za-z0-9_-]*)\s*([,}\]])',
            r': null\2',
            s,
        ),
        # 4. Unquoted keys: `{ foo: 1 }` -> `{ "foo": 1 }` (skip if it would
        #    affect strings containing colons; the regex anchors on { or , so safe)
        lambda s: re.sub(r'([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', s),
        # 5. LAST RESORT: single-quoted strings -> double-quoted. Risky because
        #    it eats apostrophes inside legitimate strings ("O'Brien's" -> "O'Brien).
        #    Only attempt if previous passes haven't fixed it.
        lambda s: re.sub(r"'([^'\\]*)'", r'"\1"', s),
    ]
    for repair in repair_passes:
        candidate = repair(candidate)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    # Out of repairs; raise the last error
    return json.loads(candidate)
