"""A source without the other version's text, when the question's version is known.

FizMiG marks what differs between the versions: a block "[SoD] ..." (a paragraph
or a box), a table row whose first cell opens with a mark (a hero of HotA only),
a cell, or a part of a cell: "Огонь наносит СМ*15+20 урона [SoD] Стена огня
наносит СМ*10+10 ...". The bounds are in the text: the renderer puts a block
between blank lines and never a blank line inside one, a row on a line of its
own, and cells between " | " (a "|" inside a cell becomes "/"); a card writes a
row as fields "Название: значение; ...". So a block or a row of the other
version goes whole, and a marked part of a cell goes up to the next mark or the
end of its cell or field. Text without a mark stays: in "X [SoD] Y" the X is the
HotA text, but how much of it Y replaces is not written ("Доспехи Помехи [SoD]
Сопротивление": Помехи alone), so a SoD question keeps X and reads the marks.
"""
import re

VERSIONS = ("SoD", "HotA")
MARK = re.compile(r"\[(SoD|HotA)\]")
OPENS = re.compile(r"^\|?\s*\[(SoD|HotA)\]")  # a block, a row or a cell that opens with a mark
CELL_END = re.compile(r" \| ?|;\s+(?=[^;:|\n]{1,40}:\s)")  # the next cell, or the next field of a card line


def cut_version(text, version):
    """text without what is marked as the other version's only (version None or unknown: text as it is)."""
    if version not in VERSIONS:
        return text
    other = VERSIONS[1 - VERSIONS.index(version)]
    out, dropping = [], False
    for line in text.split("\n"):
        if not line.strip():
            dropping = False
            out.append(line)
            continue
        row = " | " in line or line.lstrip().startswith("|")
        if _opens(line, other) and not _holds(line, version, row):
            # a block that opens with the mark goes up to the blank line; a row or a card line goes alone
            dropping = not row and (not out or not out[-1].strip() or _crumbs(out))
            continue
        if dropping and not _holds(line, version, False):
            continue  # the rest of the dropped block
        dropping = False
        out.append(_cut_marked(line, other))
    return "\n".join(out)


def _opens(text, version):
    m = OPENS.match(text)
    return bool(m) and m.group(1) == version


def _holds(line, version, row):
    """Whether a line has text of `version`: a row a cell that opens with its mark
    ("[HotA] Песок: ... | [SoD] Необитаемые холмы"), other text a mark of it."""
    if row:
        return any(_opens(cell.strip(" |"), version) for cell in line.split(" | ")[1:])
    return any(m.group(1) == version for m in MARK.finditer(line))


def _crumbs(out):
    """The only line before is the chunk's breadcrumbs ("FizMiG › ..."): the line after it opens a block."""
    return len(out) == 1 and " › " in out[0]


def _cut_marked(line, other):
    """A line without its parts marked as `other`: each from its mark to the next mark or the end of its cell."""
    keep, at = [], 0
    for m in MARK.finditer(line):
        if m.group(1) != other or m.start() < at:
            continue
        nxt = MARK.search(line, m.end())
        end = CELL_END.search(line, m.end())
        stop = min(x.start() for x in (nxt, end) if x) if (nxt or end) else len(line)
        keep.append(line[at:m.start()].rstrip(" "))
        at = stop
        keep.append(" " if at < len(line) and line[at] not in " ;|" else "")
    keep.append(line[at:])
    return "".join(keep)
