"""Builders for the compact text format (one line per call, calls separated by ';').

Each builder returns a registry.Compact: the verb(s), the usage line for the docs, and the encode/decode pair.
The error messages are part of the user-visible behaviour (a malformed model output is shown with them)."""
from ..registry import Compact


def fmt(x):
    s = f"{x:.5f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def num(tok):
    v = float(tok)
    return int(v) if v.is_integer() else v


def need(verb, rest, n):
    if len(rest) != n:
        raise ValueError(f"{verb} takes {n} argument(s), got {len(rest)}")


def noargs(verb):
    def decode(v, rest):
        need(v, rest, 0)
        return {}
    return Compact((verb,), verb, lambda a: verb, decode)


def numbers(verb, names, usage):
    """`verb N1 N2 ...`: exactly len(names) numbers."""
    def decode(v, rest):
        need(v, rest, len(names))
        return {name: num(tok) for name, tok in zip(names, rest)}
    return Compact((verb,), usage, lambda a: " ".join([verb] + [fmt(a[n]) for n in names]), decode)


def optional_number(verb, name, usage):
    """`verb` or `verb N`: the argument is None when absent."""
    def decode(v, rest):
        if len(rest) > 1:
            raise ValueError(f"{v} takes 0 or 1 argument(s), got {len(rest)}")
        return {name: num(rest[0]) if rest else None}
    return Compact((verb,), usage, lambda a: verb if a[name] is None else f"{verb} {fmt(a[name])}", decode)


def text(verb, fn, name, usage):
    """`verb free text`: the rest of the call is one string argument."""
    def encode(a):
        if ";" in a[name] or "\n" in a[name]:
            raise ValueError(f"{fn} {name} cannot contain ';' or newlines")
        return f"{verb} {a[name]}"

    def decode(v, rest):
        if not rest:
            raise ValueError(f"{v} needs a {name}")
        return {name: " ".join(rest)}
    return Compact((verb,), usage, encode, decode)


def word(verb, name, usage):
    """`verb WORD`: one token, checked later by the validator."""
    def decode(v, rest):
        need(v, rest, 1)
        return {name: rest[0]}
    return Compact((verb,), usage, lambda a: f"{verb} {a[name]}", decode)


def mapped(verb, name, table, usage):
    """`verb WORD` where WORD stands for a longer value: table maps value -> word."""
    reverse = {w: value for value, w in table.items()}

    def decode(v, rest):
        need(v, rest, 1)
        value = reverse.get(rest[0])
        if value is None:
            raise ValueError(f"unknown {v} reason {rest[0]!r}")
        return {name: value}
    return Compact((verb,), usage, lambda a: f"{verb} {table[a[name]]}", decode)
