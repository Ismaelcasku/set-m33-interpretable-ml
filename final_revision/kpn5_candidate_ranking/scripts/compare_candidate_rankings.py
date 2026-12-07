#!/usr/bin/env python3

import csv
import json
from pathlib import Path

import numpy as np


INPUT = Path("inputs")
OUTPUT = Path("results")

CANDIDATES = {
    "RLRRIRVRLSA": (6.25, None),
    "RRLRIRVRLSA": (12.5, None),
    "RIRRIRVRLSA": (3.125, 6.25),
}


def read_csv(path):
    with open(str(path), newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(str(path), "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def index_by_id(rows):

    indexed = {}

    for row in rows:
        pid = row["ID"]

        if pid in indexed:
            raise ValueError("Duplicate ID: " + pid)

        indexed[pid] = row

    return indexed


def rank_statistics(values):

    values = np.asarray(values, dtype=float)

    minimum = []
    maximum = []
    average = []

    for value in values:

        lo = 1 + int(np.sum(values < value))
        hi = int(np.sum(values <= value))

        minimum.append(lo)
        maximum.append(hi)
        average.append((lo + hi) / 2.0)

    return (
        np.asarray(minimum),
        np.asarray(maximum),
        np.asarray(average)
    )


def main():

    OUTPUT.mkdir(exist_ok=True)

    archive = index_by_id(
        read_csv(INPUT / "corrected_archive.csv")
    )

    comparison = index_by_id(
        read_csv(
            INPUT / "historical_prediction_comparison.csv"
        )
    )

    validation = read_csv(
        INPUT / "historical_replay_validation.csv"
    )

    if len(validation) != 1:
        raise ValueError("Unexpected replay validation")

    if validation[0]["passed"].lower() != "true":
        raise ValueError("Historical replay failed")

    if int(validation[0]["n"]) != 211:
        raise ValueError("Unexpected replay panel size")

    if set(archive) != set(comparison):
        raise ValueError("Candidate ID mismatch")

    if len(archive) != 211:
        raise ValueError("Expected 211 candidates")

    ids = sorted(archive)

    historical = np.array([
        float(comparison[pid]["historical_other_model"])
        for pid in ids
    ])

    corrected = np.array([
        float(comparison[pid]["corrected_predicted"])
        for pid in ids
    ])

    corrected_archive = np.array([
        float(archive[pid]["predicted"])
        for pid in ids
    ])

    if not (
        np.isfinite(historical).all()
        and np.isfinite(corrected).all()
        and np.isfinite(corrected_archive).all()
    ):
        raise ValueError("Non-finite predictions")

    if not np.allclose(
        corrected, corrected_archive,
        rtol=0, atol=1e-8
    ):
        raise ValueError("Corrected prediction mismatch")

    hmin, hmax, havg = rank_statistics(historical)
    cmin, cmax, cavg = rank_statistics(corrected)

    spearman = float(np.corrcoef(havg, cavg)[0, 1])

    htop = sorted(
        range(len(ids)),
        key=lambda i: (historical[i], ids[i])
    )[:10]

    ctop = sorted(
        range(len(ids)),
        key=lambda i: (corrected[i], ids[i])
    )[:10]

    overlap = len(set(htop) & set(ctop))

    print("=== Historical validation ===")
    print("Candidates:", len(ids))
    print("Historical replay:", validation[0]["passed"])
    print("Spearman rho: {:.6f}".format(spearman))
    print("Top-10 overlap: {}/10".format(overlap))

    if round(spearman, 3) != 0.649:
        raise ValueError("Spearman differs from manuscript")

    if overlap != 4:
        raise ValueError("Top-10 overlap differs from manuscript")

    rows = []

    for i, pid in enumerate(ids):

        rows.append({
            "ID": pid,
            "sequence": archive[pid]["sequence"],
            "historical_predicted_MIC": float(historical[i]),
            "corrected_predicted_MIC": float(corrected[i]),
            "historical_rank": int(hmin[i]),
            "historical_rank_max": int(hmax[i]),
            "historical_rank_average": float(havg[i]),
            "corrected_rank": int(cmin[i]),
            "corrected_rank_max": int(cmax[i]),
            "corrected_rank_average": float(cavg[i]),
            "delta_rank": int(cmin[i] - hmin[i]),
            "delta_rank_average": float(cavg[i] - havg[i]),
            "n_candidates": len(ids),
        })

    selected = []

    print("\n=== Synthesized candidates ===")

    for seq, mic in CANDIDATES.items():

        matches = [
            row for row in rows
            if row["sequence"] == seq
        ]

        if len(matches) != 1:
            raise ValueError(
                "Expected one match for {}".format(seq)
            )

        row = dict(matches[0])

        row["crude_MIC_uM"] = mic[0]
        row["purified_MIC_uM"] = mic[1]

        selected.append(row)

        print(
            "{} | Historical MIC: {:.3f} | "
            "Corrected MIC: {:.3f} | "
            "Rank: {}-{} -> {}-{} | "
            "Delta rank: {:+d}".format(
                seq,
                row["historical_predicted_MIC"],
                row["corrected_predicted_MIC"],
                row["historical_rank"],
                row["historical_rank_max"],
                row["corrected_rank"],
                row["corrected_rank_max"],
                row["delta_rank"]
            )
        )

    write_csv(
        OUTPUT / "all_211_candidate_rankings.csv",
        sorted(rows, key=lambda row: row["historical_rank"])
    )

    write_csv(
        OUTPUT / "synthesized_candidate_rankings.csv",
        selected
    )

    summary = {
        "n_candidates": len(ids),
        "spearman_rho": spearman,
        "top10_overlap": overlap,
        "historical_top10_boundary_tied": bool(
            hmax[htop[-1]] > 10
        ),
        "corrected_top10_boundary_tied": bool(
            cmax[ctop[-1]] > 10
        ),
        "historical_model": "plus4_pool60",
        "corrected_model": "batch5kleb60",
        "historical_replay_validation": validation[0],
        "historical_top10_ids": [ids[i] for i in htop],
        "corrected_top10_ids": [ids[i] for i in ctop],
        "numpy_version": np.__version__,
    }

    with open(str(OUTPUT / "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
