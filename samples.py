"""Read the published workbook without mutating any of its cells."""

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
PROXY = "S-ZORB.AT_5201.PV"
FIXED = [2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15]


@dataclass
class Samples:
    ids: np.ndarray
    dates: np.ndarray
    state: np.ndarray
    process: np.ndarray
    targets: np.ndarray
    tags: np.ndarray
    step: np.ndarray
    audit: dict


def bounds(s):
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)-(-?\d+(?:\.\d+)?)", re.sub("[()（） ]", "", s))
    if not m or float(m[1]) >= float(m[2]):
        raise ValueError(f"Bad range {s}")
    return float(m[1]), float(m[2])


def stamp(v):
    return (
        v
        if isinstance(v, datetime)
        else datetime.strptime(v.strip(), "%Y/%m/%d %H:%M:%S")
    )


def load():
    def read(prefix, sheet=0):
        book = load_workbook(
            next(ROOT.glob(f"附件{prefix}*.xlsx")), read_only=True, data_only=True
        )
        try:
            return list(book.worksheets[sheet].values)
        finally:
            book.close()

    table = read("一")
    spec = read("四")[1:]
    tags = np.array(table[1][16:370])
    if len(set(tags)) != 354 or list(tags) != [r[1] for r in spec] or PROXY not in tags:
        raise ValueError("Inconsistent tag dictionary")
    rows = sorted((r for r in table[3:] if r[0] is not None), key=lambda r: stamp(r[1]))
    ids = np.array([r[0] for r in rows])
    dates = np.array([stamp(r[1]).date().isoformat() for r in rows])
    if sorted(ids) != list(range(1, 326)) or len(set(dates)) != 325:
        raise ValueError("Unexpected IDs or duplicate sampling days")
    state = np.array([[r[k] for k in FIXED] for r in rows], float)
    targets = np.array([[r[3] - r[10], r[9]] for r in rows], float)
    if (
        not np.allclose(targets[:, 0], [r[11] for r in rows])
        or not np.isfinite(state).all()
        or not np.isfinite(targets).all()
    ):
        raise ValueError("Inconsistent lab results")
    raw = {r[0]: r[3] for r in read("三", 1) if r[0] in (285, 313)}
    if set(raw) != {285, 313}:
        raise ValueError("Missing source samples")
    diff = {
        str(r[0]): {"table": round(r[10], 4), "raw": raw[r[0]]}
        for r in rows
        if r[0] in raw
    }
    process = np.array([r[16:370] for r in rows], float)
    lo, hi = np.array([bounds(r[3]) for r in spec]).T
    step = np.array([r[5] for r in spec], float)
    valid = np.isfinite(step) & (step > 0) & (tags != PROXY)
    process[(process < lo) | (process > hi)] = np.nan
    audit = {
        "product_RON": diff,
        "excluded_proxy": PROXY,
        "eligible_tags": int(valid.sum()),
        "missing_or_outside_range": int(np.isnan(process[:, valid]).sum()),
    }
    return Samples(
        ids, dates, state, process[:, valid], targets, tags[valid], step[valid], audit
    )
