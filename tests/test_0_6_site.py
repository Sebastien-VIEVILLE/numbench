"""Step 0.6: the notes site (Zensical + MathJax, deployed to GitHub Pages by the CI).

Acceptance criterion: the site is online, with a test page containing an equation.

- Here: the site is built from a copy of ``mkdocs.yml`` and ``notes/`` in strict mode (any
  warning, such as a broken link or anchor, fails the build), and every equation of the
  notes must reach MathJax intact: ``$...$`` and ``$$...$$`` become elements of class
  ``arithmatex`` holding the TeX verbatim between ``\\(...\\)`` or ``\\[...\\]``.
- Online: after each deployment, the ``deploy`` job of ``.github/workflows/ci.yml``
  fetches the test page and looks for the equation of the model problem.
"""

import os
import re
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / "notes"

MODEL_EQUATION = (
    r"\partial_t u + \mathbf a\cdot\nabla u - \nu\,\Delta u = f"
    r" \quad \text{dans } \Omega\times(0, T)"
)
DELIMITERS = {"inline": (r"\(", r"\)"), "display": (r"\[", r"\]")}

# Equations of notes/test-equations.md that the Markdown would alter without protection:
# `_` and `*` (emphasis), `\` (escape character: `\{` and `\\` would lose a backslash),
# `<` and `&` (HTML). Inline equations must arrive exactly; display ones contain the line.
TRICKY = {
    "peclet": ("inline", r"\mathrm{Pe}_h = |\mathbf a|\,h/(2\nu)"),
    "subscript-star": ("inline", r"u_h^* = \sum_j U_j\,\varphi_j"),
    "star": ("inline", r"a_i * b_j"),
    "braces": ("inline", r"\{x \in \Omega : u(x) > 0\}"),
    "norm": ("inline", r"\|e\|_{L^2}"),
    "less-than": ("inline", r"0 < h \le 1"),
    "pmatrix": ("display", r"\begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix}"),
    "cases": ("display", r"(x - x_{j-1})/h & \text{sur } [x_{j-1}, x_j],\\"),
    "aligned": ("display", r"\|e\|_{L^2}^2 &= \int_\Omega e^2\,d\mathbf x \\"),
    "table": ("inline", r"\lVert e \rVert_{L^2} = \big(\int_\Omega e^2\,d\mathbf x\big)^{1/2}"),
    "admonition": ("inline", r"\mathbf a\cdot\nabla u = \nabla\cdot(\mathbf a u)"),
}

ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


class Page(HTMLParser):
    """What the tests read in a built page.

    Attributes
    ----------
    math : text of each element of class ``arithmatex`` (an equation, with its delimiters).
    math_markup : tags found inside an equation (there should be none).
    nav_math : equations inside a menu or table-of-contents link.
    text : text outside code, scripts and equations.
    scripts : ``src`` of each ``<script>``, in page order.
    h2 : titles of the ``##`` sections of the page content.
    """

    # Inside these, a `$` is literal text, not an unrecognized equation.
    SKIPPED = frozenset({"code", "pre", "script", "style"})

    def __init__(self, source: str):
        super().__init__(convert_charrefs=True)
        self.math: list[str] = []
        self.math_markup: list[str] = []
        self.nav_math: list[str] = []
        self.text: list[str] = []
        self.scripts: list[str] = []
        self.h2: list[str] = []
        self._math_depth = 0  # > 0 inside an equation (nested tags counted)
        self._skip_depth = 0
        self._in_nav_link = False
        self._in_article = 0
        self._h2: list[str] | None = None
        self.feed(source)
        self.close()

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if self._math_depth:
            self._math_depth += 1
            self.math_markup.append(tag)
            return
        if "arithmatex" in classes:
            self._math_depth = 1
            self.math.append("")
            return
        if tag == "script" and attributes.get("src"):
            self.scripts.append(attributes["src"])
        if tag in self.SKIPPED:
            self._skip_depth += 1
        elif tag == "a" and "md-nav__link" in classes:
            self._in_nav_link = True
        elif tag == "article":
            self._in_article += 1
        elif tag == "h2" and self._in_article:
            self._h2 = []

    def handle_endtag(self, tag):
        if self._math_depth:
            self._math_depth -= 1
            if not self._math_depth and self._in_nav_link:
                self.nav_math.append(self.math[-1])
            return
        if tag in self.SKIPPED and self._skip_depth:
            self._skip_depth -= 1
        elif tag == "a":
            self._in_nav_link = False
        elif tag == "article" and self._in_article:
            self._in_article -= 1
        elif tag == "h2" and self._h2 is not None:
            self.h2.append("".join(self._h2).replace("¶", "").strip())
            self._h2 = None

    def handle_data(self, data):
        if self._math_depth:
            self.math[-1] += data
            return
        if self._h2 is not None:
            self._h2.append(data)
        if not self._skip_depth:
            self.text.append(data)


def page_path(note: Path) -> Path:
    """Path, in the built site, of the page of a note (``notes/0.3.md`` -> ``0.3/index.html``)."""
    return Path("index.html") if note.stem == "index" else Path(note.stem) / "index.html"


def copy_sources(work: Path) -> None:
    """Copy what the site is built from (``mkdocs.yml`` and ``notes/``) into ``work``."""
    shutil.copy2(ROOT / "mkdocs.yml", work / "mkdocs.yml")
    shutil.copytree(NOTES, work / "notes")


def build_site(work: Path) -> subprocess.CompletedProcess:
    """Build the site of ``work`` in strict mode; its output, without colors, is returned."""
    env = {**os.environ, "NO_COLOR": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run(
        [sys.executable, "-m", "zensical", "build", "--strict"],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    result.stdout = ANSI_ESCAPE.sub("", result.stdout)
    result.stderr = ANSI_ESCAPE.sub("", result.stderr)
    return result


@pytest.fixture(scope="module")
def site(tmp_path_factory) -> Path:
    """The site built once from a copy of the sources: path of its output directory."""
    pytest.importorskip("zensical")
    work = tmp_path_factory.mktemp("notes_site")
    copy_sources(work)
    result = build_site(work)
    assert result.returncode == 0, f"strict build failed:\n{result.stdout}\n{result.stderr}"
    return work / "site"


@pytest.fixture(scope="module")
def pages(site) -> dict[str, Page]:
    """The built page of each note, parsed, keyed by the note's file stem."""
    return {
        note.stem: Page((site / page_path(note)).read_text(encoding="utf-8"))
        for note in sorted(NOTES.glob("*.md"))
    }


# --- the acceptance criterion ---------------------------------------------------------


def test_test_page_shows_the_model_equation(pages):
    """✅ The test page holds the model equation, intact, in a display equation for MathJax."""
    page = pages["test-equations"]
    left, right = DELIMITERS["display"]
    assert left + MODEL_EQUATION + right in page.math
    assert any("mathjax@3/" in src for src in page.scripts)


# --- build ----------------------------------------------------------------------------


def test_site_builds_in_strict_mode(site):
    assert (site / "index.html").is_file()


def test_every_note_is_a_page(site):
    notes = sorted(NOTES.glob("*.md"))
    assert {"index", "test-equations", "modele-methode"} <= {note.stem for note in notes}
    missing = [note.name for note in notes if not (site / page_path(note)).is_file()]
    assert not missing, f"notes without a page in the built site: {missing}"


@pytest.mark.slow
def test_broken_link_fails_the_strict_build(tmp_path):
    pytest.importorskip("zensical")
    copy_sources(tmp_path)
    with (tmp_path / "notes" / "index.md").open("a", encoding="utf-8") as file:
        file.write("\nVoir [une note absente](note-absente.md).\n")
    result = build_site(tmp_path)
    assert result.returncode != 0
    assert "note-absente.md" in result.stdout + result.stderr


# --- equations ------------------------------------------------------------------------


@pytest.mark.parametrize(("kind", "tex"), list(TRICKY.values()), ids=list(TRICKY))
def test_test_page_equations_arrive_intact(pages, kind, tex):
    left, right = DELIMITERS[kind]
    equations = pages["test-equations"].math
    if kind == "inline":
        assert left + tex + right in equations
    else:
        found = [m for m in equations if m.startswith(left) and m.endswith(right) and tex in m]
        assert found, f"{tex!r} is in no display equation of the test page"


def test_heading_math_reaches_the_table_of_contents(pages):
    assert r"\(H^1\)" in pages["test-equations"].nav_math


def test_no_markup_inside_math(pages):
    for name, page in pages.items():
        assert not page.math_markup, f"{name}: tags {page.math_markup} inside an equation"


def test_every_dollar_is_math(pages):
    """A `$` left as text is an equation that was not recognized (e.g. `$ x $`)."""
    for name, page in pages.items():
        stray = [text.strip() for text in page.text if "$" in text]
        assert not stray, f"{name}: '$' left as text, an equation was not recognized: {stray}"


def test_mathjax_config_loads_before_mathjax(pages):
    for name, page in pages.items():
        config = [i for i, src in enumerate(page.scripts) if src.endswith("javascripts/mathjax.js")]
        mathjax = [i for i, src in enumerate(page.scripts) if "mathjax@3/" in src]
        assert config, f"{name}: the MathJax configuration is not loaded"
        assert mathjax, f"{name}: MathJax 3 is not loaded"
        assert config[0] < mathjax[0], f"{name}: MathJax loads before its configuration"


def test_mathjax_config_keeps_its_backslashes():
    r"""In the JavaScript source, the delimiter \( is written "\\(": "\(" would be a mere "("."""
    lines = [
        line.strip()
        for line in (NOTES / "javascripts" / "mathjax.js").read_text("utf-8").split("\n")
    ]
    assert r'inlineMath: [["\\(", "\\)"]],' in lines
    assert r'displayMath: [["\\[", "\\]"]],' in lines
    assert 'processHtmlClass: "arithmatex"' in lines


# --- method page template -------------------------------------------------------------


def test_method_template_has_the_four_parts_in_order(pages):
    assert pages["modele-methode"].h2 == ["Dérivation", "Code", "Figure", "Ce que j'ai appris"]
