"""The data helpers live in shared/data/ (some are also run by the build tool); load them here."""

import functools
import importlib.util
from pathlib import Path

_DATA = Path(__file__).resolve().parents[1] / "shared" / "data"


@functools.lru_cache(maxsize=None)
def _load(name):
    spec = importlib.util.spec_from_file_location(name, _DATA / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fashion_mnist():
    return _load("fashion_mnist")


def faq():
    """shared/data/faq.py: the FAQ corpus, the judged queries and the review sentences."""
    return _load("faq")


def invoices():
    """shared/data/invoices.py: the invoice messages, the system message and the extraction scorer."""
    return _load("invoices")
