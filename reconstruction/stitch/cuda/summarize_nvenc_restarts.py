#!/usr/bin/env python3
"""Validate and summarize verify_nvenc_restarts --scan-blocks for the 12,085-packet X5 export."""

import argparse
import json
from pathlib import Path
from statistics import median


def require(value, message):
    if not value:
        raise ValueError(message)


def summarize(records):
    windows, frames = {}, {}
    summary = records[-1]
    require(summary["continuous"] == 12085 and summary["restarts"] == 202, "Incomplete continuous run")
    for row in records[:-1]:
        if "frame" in row:
            table, key = frames, (row["start"], row["frame"])
        else:
            table, key = windows, (row["cut"], row["preroll"])
        require(key not in table, f"Duplicate record at {key}")
        table[key] = row

    results = []
    for warm in (0, 60, 120):
        raw = aligned = p_hits = whole = 0
        satd, bits = [], []
        for cut in range(warm, 12085, 60):
            start = cut - warm
            group = windows.pop((cut, warm))
            idr, p = (frames.pop((start, i)) for i in (cut, cut + 1))
            require(group["length"] == min(60, 12085 - cut)
                    and 0 <= group["prefix"] <= group["matches"] <= group["length"]
                    and (group["prefix"] == group["length"]) == (group["matches"] == group["length"]),
                    f"Inconsistent packet counts at {cut}")
            for row in (idr, p):
                diffs = [row[k] for k in ("qpDiff", "bitsDiff", "satdDiff")]
                require(row["blocks"] == 7200 and all(type(d) is int and 0 <= d <= 7200 for d in diffs)
                        and type(row["firstBlock"]) is int and -1 <= row["firstBlock"] < 7200
                        and (row["firstBlock"] == -1) == (not any(diffs))
                        and type(row["same"]) is bool and type(row["aligned"]) is bool,
                        f"Invalid block comparison at {row['frame']}")
            require(idr["same"] == (group["prefix"] >= 1) and p["same"] == p["aligned"]
                    and (idr["same"] and p["same"]) == (group["prefix"] >= 2)
                    and (start % 120 == 60 or idr["aligned"] == idr["same"]),
                    f"Inconsistent boundary at {cut}")
            if not start:
                require(group["prefix"] == group["length"] and idr["firstBlock"] == p["firstBlock"] == -1,
                        f"Frame-zero control failed at {cut}")
                continue
            raw += idr["same"]
            aligned += idr["aligned"]
            p_hits += group["matches"] - int(idr["same"])
            whole += idr["aligned"] and group["matches"] - int(idr["same"]) == group["length"] - 1
            if idr["same"] and p["qpDiff"] == 0:
                satd.append(p["satdDiff"])
                bits.append(p["bitsDiff"])

        def spread(values):
            return [min(values), median(values), max(values)] if values else None

        results.append(dict(preroll=warm, windows=(12084 - warm) // 60, rawIdr=raw,
                            alignedIdr=aligned, matchingP=p_hits, alignedWhole=whole,
                            rawIdrAndSameFirstPQp=len(satd), satdDiff=spread(satd), bitsDiff=spread(bits)))
    require(not windows and not frames, "Unexpected restart records")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path)
    try:
        rows = [json.loads(line) for line in parser.parse_args().scan.read_text().splitlines()]
        for report in summarize(rows):
            print(json.dumps(report))
    except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
        parser.error(f"Invalid restart scan ({error})")
