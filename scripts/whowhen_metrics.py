"""Exact Who&When comparison of complete identifiers and step numbers."""


def agent_match(gold, predicted):
    """Keep case and role suffixes. Ignore only outer whitespace."""
    if gold is None or predicted is None:
        return False
    name = str(gold).strip()
    return bool(name) and name == str(predicted).strip()


def step_match(gold, predicted):
    """Compare the full nonnegative index. Zero is a valid step."""
    a, b = str(gold).strip(), str(predicted).strip()
    return (a.isascii() and b.isascii() and a.isdecimal() and b.isdecimal()
            and int(a) == int(b))
