#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np


SPECIES = (
    "E_coli",
    "P_aeruginosa",
    "K_pneumoniae"
)

EXPECTED = {
    ("E_coli", 4): (12, 23, 35),
    ("E_coli", 5): (13, 34, 57),
    ("E_coli", 6): (3, 0, 2),
    ("P_aeruginosa", 4): (12, 21, 43),
    ("P_aeruginosa", 5): (11, 20, 36),
    ("P_aeruginosa", 6): (4, 3, 3),
    ("K_pneumoniae", 4): (11, 19, 33),
    ("K_pneumoniae", 5): (5, 5, 9),
    ("K_pneumoniae", 6): (3, 2, 2),
}


def read_csv(path):
    with open(str(path), newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with open(str(path), "w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def load_inputs(input_dir):

    sources = [
        (
            "ecoli_out_of_fold_predictions.csv",
            "ecoli"
        ),
        (
            "paer_kpn_predictions_490536.csv",
            "paer_kpn"
        ),
        (
            "kpn5_corrected_predictions_490662.csv",
            "kpn5_corrected"
        ),
    ]

    groups = defaultdict(dict)

    for filename, source in sources:

        rows = read_csv(input_dir / filename)

        for row in rows:

            if source == "ecoli":
                species = "E_coli"
                charge = int(row["arm_charge"])
                observed = float(row["MIC_uM"])
                predicted = float(row["rf_original"])
                model = "archived_out_of_fold_RF"

            else:
                species = row["species"]
                charge = int(row["charge"])
                observed = float(row["MIC_tetramer_uM"])
                predicted = float(row["rf_output"])
                model = row["model"]

            key = (species, charge)
            peptide = row["peptide_id"]

            # K. pneumoniae +5 must originate exclusively
            # from the corrected charge-specific model.
            if key == ("K_pneumoniae", 5):

                if source != "kpn5_corrected":
                    raise ValueError(
                        "Unexpected historical Kpn +5 row"
                    )

                if model != "batch5kleb60":
                    raise ValueError(
                        "Incorrect Kpn +5 model"
                    )

            if source == "kpn5_corrected":
                if key != ("K_pneumoniae", 5):
                    raise ValueError(
                        "Unexpected corrected prediction group"
                    )

            if peptide in groups[key]:
                raise ValueError(
                    "Duplicated peptide: {}".format(peptide)
                )

            if not np.isfinite(observed) or observed <= 0:
                raise ValueError("Invalid experimental MIC")

            if not np.isfinite(predicted):
                raise ValueError("Invalid RF prediction")

            groups[key][peptide] = {
                "peptide_id": peptide,
                "species": species,
                "arm_charge": charge,
                "model": model,
                "predicted": predicted,
                "experimental_mic": observed,
                "source": filename,
            }

    if set(groups.keys()) != set(EXPECTED.keys()):
        raise ValueError("Unexpected species-charge groups")

    return groups


def assign_ranks(groups):

    ranked_groups = {}
    output = []

    for key in sorted(groups):

        rows = sorted(
            groups[key].values(),
            key=lambda r: (
                r["predicted"],
                r["peptide_id"]
            )
        )

        assigned = {}

        for i, row in enumerate(rows, 1):

            prediction = row["predicted"]

            row["rank"] = assigned.setdefault(
                prediction, i
            )

            output.append(row)

        ranked_groups[key] = rows

    return ranked_groups, output


def pairwise_counts(ranks, mic):

    i, j = np.triu_indices(len(ranks), k=1)

    a = mic[..., i]
    b = mic[..., j]

    eligible = (
        np.maximum(a, b)
        > 2.0 * np.minimum(a, b)
    )

    concordant = (
        ((ranks[i] - ranks[j]) * (a - b) > 0)
        & eligible
    )

    return (
        concordant.sum(axis=-1),
        eligible.sum(axis=-1)
    )


def validate_observed(groups):

    observed_rows = []
    arrays = {}

    print("\n=== Observed concordance validation ===")

    for key in sorted(groups):

        rows = groups[key]

        ranks = np.array(
            [r["rank"] for r in rows],
            dtype=int
        )

        mic = np.array(
            [r["experimental_mic"] for r in rows],
            dtype=float
        )

        c, e = pairwise_counts(ranks, mic)

        actual = (
            len(rows),
            int(c),
            int(e)
        )

        expected = EXPECTED[key]

        if actual != expected:
            raise ValueError(
                "{}: observed {} != expected {}".format(
                    key, actual, expected
                )
            )

        print(
            "{} +{}: n={}, concordant={}/{}, PASS".format(
                key[0], key[1], len(rows), c, e
            )
        )

        arrays[key] = (ranks, mic, int(c), int(e))

        observed_rows.append({
            "species": key[0],
            "arm_charge": key[1],
            "n_peptides": len(rows),
            "concordant_pairs": int(c),
            "eligible_pairs": int(e),
            "concordance": float(c) / e,
        })

    return arrays, observed_rows


def permutation_test(arrays, n_perm, seed, batch_size):

    # Compatible with NumPy 1.13.3.
    rng = np.random.RandomState(seed)

    results = []
    histogram_rows = []

    for species in sorted(SPECIES):

        strata = [
            arrays[(species, q)]
            for q in (4, 5, 6)
        ]

        observed = sum(s[2] for s in strata)
        denominator = sum(s[3] for s in strata)

        histogram = np.zeros(
            denominator + 1,
            dtype=np.int64
        )

        for start in range(0, n_perm, batch_size):

            k = min(batch_size, n_perm - start)

            total = np.zeros(k, dtype=np.int64)

            for ranks, mic, c_obs, e_obs in strata:

                # Independent peptide-level permutations
                # within each charge stratum.
                indices = rng.random_sample(
                    (k, len(mic))
                ).argsort(axis=1)

                permuted_mic = mic[indices]

                c_perm, e_perm = pairwise_counts(
                    ranks,
                    permuted_mic
                )

                # Eligibility count must be constant.
                if not np.all(e_perm == e_obs):
                    raise RuntimeError(
                        "Permutation changed denominator"
                    )

                total += c_perm

            histogram += np.bincount(
                total,
                minlength=denominator + 1
            )

        if histogram.sum() != n_perm:
            raise RuntimeError("Invalid histogram size")

        exceedances = int(
            histogram[observed:].sum()
        )

        p_value = (
            (exceedances + 1.0)
            / (n_perm + 1.0)
        )

        support = np.arange(len(histogram))

        null_mean = (
            float(np.dot(support, histogram))
            / (n_perm * denominator)
        )

        lo, hi = np.searchsorted(
            np.cumsum(histogram),
            [0.025 * n_perm, 0.975 * n_perm]
        )

        mc_se = np.sqrt(
            p_value * (1.0 - p_value) / n_perm
        )

        results.append({
            "species": species,
            "n_peptides": sum(len(s[0]) for s in strata),
            "concordant_pairs": observed,
            "eligible_pairs": denominator,
            "observed_concordance": (
                float(observed) / denominator
            ),
            "null_mean": null_mean,
            "null_95_low": float(lo) / denominator,
            "null_95_high": float(hi) / denominator,
            "n_permutations": n_perm,
            "exceedances": exceedances,
            "p_one_sided": p_value,
            "monte_carlo_se": float(mc_se),
            "seed": seed,
        })

        for i, frequency in enumerate(histogram):

            histogram_rows.append({
                "species": species,
                "concordant_pairs": i,
                "concordance": float(i) / denominator,
                "frequency": int(frequency),
                "seed": seed,
            })

        print(
            "{}: {}/{} ({:.4f}), p={:.6f}".format(
                species,
                observed,
                denominator,
                float(observed) / denominator,
                p_value
            )
        )

    return results, histogram_rows


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--inputs", default="inputs", type=Path
    )

    parser.add_argument(
        "--output", required=True, type=Path
    )

    parser.add_argument(
        "--n-perm", default=1000000, type=int
    )

    parser.add_argument(
        "--seed", default=42, type=int
    )

    parser.add_argument(
        "--batch-size", default=10000, type=int
    )

    args = parser.parse_args()

    if args.n_perm <= 0 or args.batch_size <= 0:
        parser.error("Permutation and batch sizes must be positive")

    print("NumPy:", np.__version__)
    print("Seed:", args.seed)
    print("Permutations:", args.n_perm)

    groups = load_inputs(args.inputs)
    ranked, ranked_rows = assign_ranks(groups)

    arrays, observed_rows = validate_observed(ranked)

    args.output.mkdir(
        parents=True,
        exist_ok=False
    )

    write_csv(
        args.output / "reconstructed_rankings.csv",
        ranked_rows
    )

    write_csv(
        args.output / "observed_concordance.csv",
        observed_rows
    )

    print("\n=== Charge-stratified permutation test ===")

    results, histograms = permutation_test(
        arrays,
        args.n_perm,
        args.seed,
        args.batch_size
    )

    write_csv(
        args.output / "permutation_results.csv",
        results
    )

    write_csv(
        args.output / "null_histograms.csv",
        histograms
    )

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
