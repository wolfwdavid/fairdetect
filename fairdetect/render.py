"""Fill templates/*.tmpl with numbers from results/summary.json so that no number in the
README or paper is typed by hand. `uv run python -m fairdetect.render`.

Placeholder syntax: {{dotted.path|format}}; `d.` is short for `detectors.`. Formats:
  pct   0.1234 -> 12.3%          ci    [0.01, 0.2] -> [1.0%, 20.0%]
  pp    0.1234 -> +12.3 pp       ppci  [0.01, 0.2] -> [+1.0, +20.0]
  f2/f3 fixed decimals           f2ci  [a, b] -> [a, b] with two decimals
  int   integer                  (none) str()
"""
import json
import re

from . import data

FORMATS = {
    "pct": lambda v: f"{100 * v:.1f}%",
    "ci": lambda v: f"[{100 * v[0]:.1f}%, {100 * v[1]:.1f}%]",
    "pp": lambda v: f"{100 * v:+.1f} pp",
    "ppci": lambda v: f"[{100 * v[0]:+.1f}, {100 * v[1]:+.1f}]",
    "f2": lambda v: f"{v:.2f}",
    "f3": lambda v: f"{v:.3f}",
    "f2ci": lambda v: f"[{v[0]:+.2f}, {v[1]:+.2f}]",
    "int": lambda v: f"{int(v):,}",
    None: str,
}
PLACEHOLDER = re.compile(r"\{\{\s*([\w.]+)\s*(?:\|\s*(\w+)\s*)?\}\}")


def render(template, summary):
    def fill(match):
        path, fmt = match.group(1), match.group(2)
        value = summary
        for part in re.sub(r"^d\.", "detectors.", path).split("."):
            value = value[part]  # KeyError on a stale placeholder is the point
        return FORMATS[fmt](value)

    return PLACEHOLDER.sub(fill, template)


if __name__ == "__main__":
    summary = json.loads((data.ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    for src, dest in (("README.md.tmpl", "README.md"), ("paper.md.tmpl", "paper/paper.md")):
        text = render((data.ROOT / "templates" / src).read_text(encoding="utf-8"), summary)
        out = data.ROOT / dest
        out.parent.mkdir(exist_ok=True)
        out.write_text(text, encoding="utf-8", newline="\n")
        print("wrote", out)
