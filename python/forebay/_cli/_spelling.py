"""The library's messages in the command's spelling: `--root-dir` for `root_dir=`."""

from __future__ import annotations

import ast
import re
import shlex
from collections.abc import Collection

#: Phrases that are about Python, and what to do on a command line.
_PHRASES = {
    "Pass one pattern as a string, or expand each with glob.glob(pattern, recursive=True)": (
        "Give one quoted pattern, or let the shell expand them"
    ),
    "forebay.ingest.tokenize(column=forebay.ingest.Chat(...))": "forebay ingest tokenize --chat",
    "a Chat column takes": "--chat takes",
}
_CALL = re.compile(r"forebay\.(index|ingest)\.([a-z]\w*)\(('[^']*'(?:, '[^']*')*)\)")
_FUNCTION = re.compile(r"\bforebay\.(index|ingest)\.([a-z]\w*)(?:\((\w+)=\))?")
_MEMBER = re.compile(r"\b(?:forebay\.(?:\w+\.)*)?(TokenFormat|DType|Codec|Encoder)\.([A-Z]\w*)")
_FEATURE = re.compile(r"\bforebay\.index\.(Bytes|Str|Int|Float)\('([^']*)'\)")
_TEMPLATE = re.compile(r"\bTemplate\(('[^']*'|\"[^\"]*\")\)")


def spelled(text: str, options: Collection[str], places: Collection[str]) -> str:
    """`text` with Python's names as the command has them.

    `options` are the parameters that the command takes as options, and `places` those it takes by
    their place. Other names stay as they are."""

    def name(parameter: str) -> str:
        if parameter in places:
            return parameter.upper()
        return "--" + parameter.replace("_", "-") if parameter in options else parameter + "="

    def member(m: re.Match[str]) -> str:
        from forebay import index, options as enums

        members = getattr(enums, m[1], None) or getattr(index, m[1])
        found = members.__members__.get(m[2])
        return m[0] if found is None else str(found.value)

    def call(m: re.Match[str]) -> str:
        given = ast.literal_eval(f"[{m[3]}]")
        return f"forebay {m[1]} {m[2]} {shlex.join(given)}"

    def function(m: re.Match[str]) -> str:
        command = f"forebay {m[1]} {m[2]}"
        return command if m[3] is None else f"{command}: {name(m[3])}"

    def argument(m: re.Match[str]) -> str:
        value = m[2] or ""
        if value[:1] in ("(", "["):
            value = " ".join(re.findall(r"'([^']*)'", value))
        return " ".join(x for x in (name(m[1]), "" if value == "True" else value) if x)

    for phrase, instead in _PHRASES.items():
        text = text.replace(phrase, instead)
    text = _FEATURE.sub(lambda m: f"{m[1].lower()}:{m[2]}", text)
    text = _CALL.sub(call, text)
    text = _FUNCTION.sub(function, text).replace("::", ":")
    text = _MEMBER.sub(member, text)
    text = _TEMPLATE.sub(r"the pattern \1", text)
    # Not a part of a path, such as /data/seed=0/.
    known = "|".join(map(re.escape, sorted({*options, *places})))
    return re.sub(
        rf"(?<![\w/'\"-])({known})=(\([^()]*\)|\[[^\]]*\]|[\w'\"][^\s,;:)]*)?", argument, text
    )
