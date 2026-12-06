# Run log · Day 4 · Paper-figures notebook on digits and Fashion-MNIST

- Notebook: `svd_compression_paper_figures_26i-8015.ipynb`, `DATASETS = ["digits", "fashion"]`, fresh kernel, Run All on 6 Dec 2026 (outputs saved 18:37 PKT, UTC+5). 4 code cells, all with output, 0 errors.
- Environment: python 3.14.0, numpy 2.5.3, scikit-learn 1.9.0, matplotlib 3.11.1, the same as the full-experiments runs (Days 1–3).
- No test data is loaded. Test accuracies in the Part A tables are read from `results/final_{dataset}_test_table.csv` and `results/final_{dataset}_test_tables.txt`.
- `svd_compression_full_experiments_26i-8015.ipynb` was not changed.
- All checks pass, and every number that existed before is reproduced exactly, including Part A validation accuracy at every k (no difference listed by the 0.001-tolerance check).
- An earlier run of this notebook the same day used a different environment (python 3.12.4, scikit-learn 1.7.2) and gave Part A validation accuracies that differed from the full-experiments run by up to 5 of 10,000 images (see `RUN_LOG_day4_digits_test.md`). In the main environment the difference is zero, so the earlier gap came from the different scikit-learn version. The 0.001 tolerance stays in the check as a safeguard and prints any difference.
- Files: `results/partA_digits.png`, `results/partA_digits_tables.txt`, `results/partA_fashion.png`, `results/partA_fashion_tables.txt`, `results/digits_vs_fashion_tables.txt`, `results/digits_vs_fashion_lowrank.png`.

## Printed output
```
python 3.14.0 | numpy 2.5.3 | sklearn 1.9.0 | matplotlib 3.11.1
digits | train (1078, 64) | val (359, 64) | KS [1, 2, 5, 10, 20, 50]
fashion | train (50000, 784) | val (10000, 784) | KS [1, 2, 5, 10, 20, 50, 100, 200]
=== Part A: digits (train 1078 x 64, validation 359) ===
ranks for image energy: 80% -> 13, 90% -> 21, 95% -> 28, 99% -> 41  (of d = 64)
    k  energy kept  train MSE (Eckart-Young)  train MSE (measured)  val MSE  A acc (val)  A acc (test, from CSV)
    1        0.147                0.06255942            0.06255942   0.0619        0.357                   0.336
    2        0.284                0.05248646            0.05248646   0.0518        0.599                   0.611
    5        0.548                0.03318179            0.03318179   0.0334        0.850                   0.811
   10        0.739                0.01913408            0.01913408   0.0195        0.936                   0.917
   20        0.896                0.00763752            0.00763752   0.0081        0.953                   0.950
   50        1.000                0.00002595            0.00002595   0.0001        0.958                   0.953
full-pixel classifier test accuracy (from results/final_digits_test_tables.txt): 0.956

Consistency checks
✔ train MSE (Eckart-Young) = train MSE (measured) at every k (max rel. diff 7.8e-16 < 1e-10)
✔ A acc (val) = CSV val_mean for Part A at every k, within 0.001 (1 of 359 validation images)

=== Part A: fashion (train 50000 x 784, validation 10000) ===
ranks for image energy: 80% -> 24, 90% -> 84, 95% -> 187, 99% -> 459  (of d = 784)
    k  energy kept  train MSE (Eckart-Young)  train MSE (measured)  val MSE  A acc (val)  A acc (test, from CSV)
    1        0.290                0.06175676            0.06175676   0.0617        0.276                   0.279
    2        0.468                0.04628836            0.04628836   0.0463        0.513                   0.509
    5        0.616                0.03337163            0.03337163   0.0335        0.705                   0.700
   10        0.720                0.02435956            0.02435956   0.0244        0.766                   0.755
   20        0.785                0.01869101            0.01869101   0.0187        0.807                   0.803
   50        0.863                0.01194287            0.01194287   0.0120        0.837                   0.827
  100        0.912                0.00762209            0.00762209   0.0077        0.851                   0.842
  200        0.954                0.00402637            0.00402637   0.0041        0.857                   0.843
full-pixel classifier test accuracy (from results/final_fashion_test_tables.txt): 0.841

Consistency checks
✔ train MSE (Eckart-Young) = train MSE (measured) at every k (max rel. diff 5.2e-15 < 1e-10)
✔ A acc (val) = CSV val_mean for Part A at every k, within 0.001 (10 of 10000 validation images)
✔ ranks for 90% energy = 84 (got 84)
✔ val MSE = recon MSE column of results/full_fashion_tables.txt to 4 decimals at every k

=== digits: seed 42 network, 37 epochs, val acc 0.950; W is 64x256; ranks for 90% weight energy: 44 of 64 ===
    k  W energy kept  image energy in kept dirs  plain SVD (val)  data-aware SVD (val)
    1          0.082                      0.032            0.217                 0.097
    2          0.147                      0.055            0.429                 0.295
    5          0.302                      0.114            0.819                 0.791
   10          0.463                      0.728            0.947                 0.947
   20          0.646                      0.780            0.953                 0.947
   50          0.946                      0.940            0.953                 0.950
(image energy along all directions of W sums to 1.000)

=== fashion: seed 42 network, 32 epochs, val acc 0.890; W is 784x256; ranks for 90% weight energy: 120 of 256 ===
    k  W energy kept  image energy in kept dirs  plain SVD (val)  data-aware SVD (val)
    1          0.055                      0.002            0.179                 0.104
    2          0.101                      0.005            0.172                 0.267
    5          0.221                      0.021            0.440                 0.574
   10          0.352                      0.073            0.541                 0.785
   20          0.515                      0.148            0.769                 0.863
   50          0.731                      0.427            0.872                 0.888
(image energy along all directions of W sums to 0.755)
Consistency checks (against the full-experiments run)
✔ seed-42 epochs = 32 (got 32)
✔ validation accuracy = 0.890 (got 0.890)
✔ weight ranks for 90% = 120 (got 120)
✔ image energy in kept directions at k = 10 = 0.073 (got 0.073)

Comparison (validation; seed-42 network)
dataset     d  image ranks for 90%  weight ranks for 90% (of min(m,n))  image energy in W top-10  full acc (val)  plain k=10 (val)  data-aware k=10 (val)
digits     64                   21                            44 of 64                     0.728           0.950             0.947                  0.947
fashion   784                   84                          120 of 256                     0.073           0.890             0.541                  0.785
```

## What the run shows
- Part A: the training reconstruction error equals the Eckart–Young value Σ_(i>k) σᵢ² / (N·d) at every k (max relative difference 5.2e-15 on Fashion-MNIST, 7.8e-16 on digits). Fashion-MNIST needs 24, 84, 187 and 459 of 784 directions for 80%, 90%, 95% and 99% of the image energy.
- Digits vs Fashion-MNIST: on both datasets the first-layer weights are not low-rank (44 of 64 and 120 of 256 ranks for 90% of the weight energy). On digits 0.728 of the image energy lies in W's top-10 directions and plain rank-10 SVD keeps 0.947 of 0.950; on Fashion-MNIST only 0.073 does and plain rank-10 SVD keeps 0.541 of 0.890, against 0.785 for data-aware SVD.
