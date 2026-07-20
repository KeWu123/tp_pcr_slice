# Dataset splits

`PROMISE12_hybrid` is the recommended paper-valid protocol: foreground-positive slices are selected only for the labeled cases, while every slice from unlabeled cases is retained.

`PROMISE12_label_gt1000_legacy` reproduces the historical `label.sum() > 1000` filtering experiment. It uses ground-truth labels to filter the nominally unlabeled set, so results from this split must be marked as diagnostic and must not be used as the main paper comparison.
