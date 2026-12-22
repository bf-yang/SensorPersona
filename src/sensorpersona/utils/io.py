"""Read sparse sensor tables and publish complete outputs atomically."""

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


def read_table(path, **kwargs):
    """Keep SSIDs, speaker labels and nanosecond timestamps as strings."""
    return pd.read_csv(path, dtype=str, keep_default_na=False,
                       na_values=["", "None", "nan", "nan nan", "NaN", "null"], **kwargs)


@contextmanager
def output_file(destination):
    """Avoid partially overwriting a saved profile if a run fails."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            newline="", delete=False) as handle:
        temp = Path(handle.name)
        try:
            yield handle
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def write_json(path, value):
    with output_file(path) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
