# SET-M33 interpretable machine-learning analyses

Code for “Interpretable machine learning identifies target-dependent predictive patterns for a dendrimeric antimicrobial peptide.”

## Contents

- `network_analysis/`: physicochemical similarity networks, candidate selection, and PageRank–L33 analysis (Table S6).
- `scaffold_transfer/`: within-charge linear-to-tetramer rank concordance, network coverage and per-peptide ranks (Tables S7–S8).
- `leakage_controlled_validation/`: paired global and nested feature-selection validation.
- `post_weka_robustness/`: surrogate fidelity, SHAP, grouped-SHAP UMAP and robustness analyses.
- `post_weka_robustness/s2_tables/`: effective dimensionality and charge-dependent PCA/UMAP metrics for Tables S2.1–S2.3.
- `publication_figures/`: figure generator, plotting data and rendered figures.

- `final_revision/`: charge-stratified permutation testing of linear-to-tetramer transferability and historical versus corrected K. pneumoniae +5 candidate rankings.

## Data

Study data and numerical outputs: https://doi.org/10.5281/zenodo.24946273

All versions: https://doi.org/10.5281/zenodo.20530642

Interpretability includes 3,918 E. coli analogs (1,874 at charge +5), 5,383 P. aeruginosa analogs and 1,174 K. pneumoniae analogs. Candidate-selection inputs are available in package 02 at https://doi.org/10.5281/zenodo.22014734. These two analyses use separate data roots.

See `docs/DATA_AND_ZENODO.md` for file locations and `post_weka_robustness/REPRODUCING_ANALYSES.md` for execution commands.

## Methods

Random Forest surrogates are fitted to WEKA predictions. TreeSHAP provides descriptor-level attributions. Descriptors are grouped from their charge-dependent mean signed SHAP profiles using zero filling, StandardScaler and KMeans (six groups for E. coli and P. aeruginosa; three for K. pneumoniae). Each candidate is represented by its within-group mean signed SHAP and projected by Euclidean UMAP.

UMAP geometry metrics use the complete candidate library. Parameter-grid charge metrics use a fixed balanced subset. Tables S2.1–S2.3 use 20 balanced draws per charge; their calculation is specified in `post_weka_robustness/s2_tables/METHODS.md`.

The leakage audit compares `legacy_global` and `nested_matched` on 11 datasets, ten seeds and five folds: 1,100 outer Random Forest fits. Network construction, thresholds and candidate ranking are described in `network_analysis/README.md`.

## Additional revision analyses

The linear-to-tetramer ranking analysis was extended using
charge-stratified permutation testing at the peptide level,
accounting for dependence among pairwise comparisons.
Two independent runs of 1,000,000 permutations were performed
using seeds 42 and 2026.

| Species | Concordant pairs | Concordance | One-sided p-value |
|---|---:|---:|---:|
| E. coli | 57/94 | 60.64% | 0.1530 |
| P. aeruginosa | 44/82 | 53.66% | 0.3878 |
| K. pneumoniae | 26/44 | 59.09% | 0.2823 |

The reported p-values correspond to seed 42. None of the
species showed statistically significant positive ranking
transfer at the nominal 0.05 threshold.

Historical and corrected K. pneumoniae +5 predictions were
compared across 211 candidate sequences. Their rankings
showed a Spearman correlation of 0.649 and a top-10 overlap
of 4/10. Original and corrected global ranks are reported
for the three synthesized candidates.

Corrected predictions constitute a retrospective analysis
and did not guide the original synthesis decisions.
Experimental MIC measurements remain unchanged.

See `docs/REPRODUCIBILITY.md` for execution commands and
`docs/DATA_AND_ZENODO.md` for data availability.

## Citation and license

Software metadata are provided in `CITATION.cff`. Cite the associated manuscript and study-data archive. No explicit software license is assigned.
