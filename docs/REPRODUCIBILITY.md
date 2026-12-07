# Reproducing the analyses

1. Obtain the data packages listed in `DATA_AND_ZENODO.md`.
2. Install the environment specified by each module.
3. Run the surrogate/SHAP/UMAP and S2 commands in `../post_weka_robustness/REPRODUCING_ANALYSES.md`.
4. Run network selection against its candidate-selection data root using `../network_analysis/README.md`.
5. Run the paired leakage audit using its module README.
6. Generate publication figures using `../publication_figures/README.md`.

Configuration files specify model parameters, selected pools, similarity thresholds and sampling seeds. Task completion records include input fingerprints and output checksums.

## Additional revision analyses

The reference computational environment was Python 3.6.9
and NumPy 1.13.3.

Extract `08_SET_M33_final_revision.tar.gz` and verify its
SHA-256 checksums before reproducing the analyses.

From the GitHub repository root, copy the archived inputs:

```bash
DATA=/path/to/08_SET_M33_final_revision

cp -a "$DATA/permutation_test/inputs" \
    final_revision/permutation_test/

cp -a "$DATA/kpn5_candidate_ranking/inputs" \
    final_revision/kpn5_candidate_ranking/
```

### Charge-stratified permutation analysis

```bash
cd final_revision/permutation_test

python3 scripts/permutation_test.py \
    --inputs inputs \
    --output results/seed42 \
    --n-perm 1000000 \
    --seed 42

python3 scripts/permutation_test.py \
    --inputs inputs \
    --output results/seed2026 \
    --n-perm 1000000 \
    --seed 2026

cd ../..
```

Seed 42 provides the main reported results. Seed 2026
provides an independent Monte Carlo reproducibility check.

### Historical and corrected candidate rankings

```bash
cd final_revision/kpn5_candidate_ranking

python3 scripts/compare_candidate_rankings.py

cd ../..
```

Compare the generated CSV and JSON files with the archived
reference outputs. Perform reproduction in a working copy
to preserve the original archived results.

Do not commit extracted input datasets or generated numerical
outputs to GitHub.
