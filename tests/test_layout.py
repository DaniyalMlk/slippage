"""The README's layout table names every module, once, and nothing else.

The table is the map a reader uses to find their way into the package. It had
listed 13 of the package's modules while the package grew to 22, because a
module is added in one file and the table lives in another, and nothing
compared the two. This does.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

import slippage

README = Path(__file__).resolve().parent.parent / "README.md"
PACKAGE = Path(slippage.__file__).resolve().parent

#: Files that are machinery rather than a part a reader would look for.
NOT_LISTED = frozenset({"__init__", "__main__"})


def layout_section(text: str) -> str:
    """The text under ``## Layout``, stopping at the next second-level heading."""
    match = re.search(r"^## Layout\n(.*?)(?=^## )", text, re.M | re.S)
    if match is None:
        raise AssertionError("the README has no ## Layout section followed by another")
    return match.group(1)


def listed_modules(section: str) -> list[str]:
    """Every backticked name in the first column of the table, in order."""
    names: list[str] = []
    for row in re.findall(r"^\|(.+?)\|", section, re.M):
        cell = row.strip()
        if set(cell) <= {"-", ":", " "} or cell.lower() == "module":
            continue
        names.extend(re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)`", cell))
    return names


def package_modules(folder: Path) -> set[str]:
    return {path.stem for path in folder.glob("*.py")} - NOT_LISTED


def problems(listed: list[str], modules: set[str]) -> list[str]:
    """What is wrong with a table listing ``listed`` for a package of ``modules``."""
    found: list[str] = []
    missing = sorted(modules - set(listed))
    if missing:
        found.append(f"not in the table: {missing}")
    stale = sorted(set(listed) - modules)
    if stale:
        found.append(f"in the table and not a module: {stale}")
    twice = sorted(name for name, count in Counter(listed).items() if count > 1)
    if twice:
        found.append(f"in the table more than once: {twice}")
    return found


def test_the_table_lists_every_module_once_and_nothing_else() -> None:
    listed = listed_modules(layout_section(README.read_text(encoding="utf-8")))
    assert problems(listed, package_modules(PACKAGE)) == []


# --- the predicate, against tables built for the purpose ------------------- #

TABLE = """## Layout

| module | contents |
|---|---|
| `types`, `series` | values |
| `fees` | fees |

## Conventions

| `later` | a table further down is not the layout |
"""


def test_the_section_stops_at_the_next_heading() -> None:
    assert listed_modules(layout_section(TABLE)) == ["types", "series", "fees"]


def test_a_complete_table_has_no_problems() -> None:
    assert problems(["types", "series", "fees"], {"types", "series", "fees"}) == []


def test_a_module_added_without_a_row_is_reported() -> None:
    assert problems(["types", "series"], {"types", "series", "fees"}) == [
        "not in the table: ['fees']"
    ]


def test_a_row_for_a_module_that_has_gone_is_reported() -> None:
    assert problems(["types", "gone"], {"types"}) == ["in the table and not a module: ['gone']"]


def test_a_module_listed_twice_is_reported() -> None:
    assert problems(["types", "types"], {"types"}) == ["in the table more than once: ['types']"]


def test_names_in_the_contents_column_are_not_read_as_modules() -> None:
    section = "| `io`, `cli` | the `slippage` command |\n"
    assert listed_modules(section) == ["io", "cli"]


def test_the_package_modules_exclude_the_machinery(tmp_path: Path) -> None:
    for name in ("__init__", "__main__", "types", "fees"):
        (tmp_path / f"{name}.py").write_text("", encoding="utf-8")
    (tmp_path / "py.typed").write_text("", encoding="utf-8")
    assert package_modules(tmp_path) == {"types", "fees"}


def test_a_readme_without_the_section_is_an_error() -> None:
    with pytest.raises(AssertionError, match="no ## Layout"):
        layout_section("## Something else\n\ntext\n")
