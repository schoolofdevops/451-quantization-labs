"""Where a module's work folder is: `<module>/work/`, or `m13/work/briefs/<brief>/` for a capstone brief."""

from pathlib import Path

from quantkit.pins import KitError

BRIEFS = ("visual-classifier", "semantic-search", "structured-extraction", "shared-endpoint")


def work_dir(root, module, brief=None):
    """The work folder of `module`. A brief gets its own folder inside module 13 (manifest, records, report)."""
    if brief is None:
        return Path(root) / module / "work"
    if module != "m13":
        raise KitError(f"--brief belongs to the capstone: use --module m13 (got {module})")
    if brief not in BRIEFS:
        raise KitError(f"unknown brief '{brief}': one of {', '.join(BRIEFS)}")
    return Path(root) / module / "work" / "briefs" / brief
