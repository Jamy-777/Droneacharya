"""Feature caches keyed by everything that can change the features.

The key hashes the compute function's source, the parameters, the feature and
reader code (signal.py, index tables code) and the index tables of the datasets
involved, so a change to any of them recomputes instead of reusing stale numbers.

Recomputing needs the raw data, which may be on another disk. The feature files the
recorded results came from are therefore listed in configs/recorded_caches.json, by
call site (compute source, parameters, datasets). When the code has changed since and
the raw data is absent, the recorded file is used and a warning says so.
"""
import hashlib
import inspect
import json
import warnings
from functools import lru_cache
from pathlib import Path

from .paths import INDEX

PACKAGE = Path(__file__).resolve().parent
CODE_FILES = ("signal.py", "baselines.py", "features.py", "rf_common.py", "rf_features.py", "cnn.py", "index/tables.py", "index/acoustic.py")
RECORDED = PACKAGE.parents[1] / "configs" / "recorded_caches.json"


def call_site(compute, params, datasets):
    """Identity of a cached computation, independent of the feature code's version."""
    text = inspect.getsource(compute) + json.dumps(params, sort_keys=True) + json.dumps(sorted(datasets))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def code_key(compute, params, datasets, code=()):
    """Hash of everything that can change the features; `code` names further package files the compute uses."""
    digest = hashlib.sha256(inspect.getsource(compute).encode() + json.dumps(params, sort_keys=True).encode())
    for name in (*CODE_FILES, *code):
        path = PACKAGE / name
        # line endings depend on the git checkout, not on the code
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") if path.exists() else b"")
    for dataset in sorted(datasets):
        for table in ("captures", "artifacts"):
            digest.update((INDEX / dataset / f"{table}.parquet").read_bytes())
    return digest.hexdigest()[:12]


@lru_cache(maxsize=None)
def _recorded():
    return json.loads(RECORDED.read_text(encoding="utf-8")) if RECORDED.exists() else {}


def key(compute, params, datasets, code=()):
    current = code_key(compute, params, datasets, code)
    entry = _recorded().get(call_site(compute, params, datasets))
    if entry is None or current == entry["key"]:
        return current
    if current == entry.get("same_features_as_code"):     # an edit checked not to change these features
        return entry["key"]
    from . import signal
    missing = [d for d in datasets if not signal.available(d)]
    if not missing:
        return current
    warnings.warn(f"{entry['file']}: using the recorded features; the code changed since they were made and the raw "
                  f"data to recompute them is not on disk ({', '.join(missing)})", stacklevel=2)
    return entry["key"]


def only_file(folder, pattern):
    """The single cached file matching `pattern`; several versions side by side are an error, never a silent pick."""
    found = sorted(Path(folder).glob(pattern))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one {pattern} in {folder}, found {[p.name for p in found]}")
    return found[0]


def cached(folder, name, compute, params, datasets):
    path = Path(folder) / f"{name}-{key(compute, params, datasets)}.features.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows), encoding="utf-8")
    return rows
