# Run log · Day 4 · Paper-figures notebook, test run on UCI digits

- Date and time (PKT, UTC+5): 2026-12-06 17:09:24 to 17:10:00 (full notebook, 36 s)
- Notebook: `svd_compression_paper_figures_26i-8015.ipynb`, run with `DATASETS = ["digits"]`; saved afterwards with `DATASETS = ["digits", "fashion"]` and all outputs cleared.
- Data: UCI digits, train 1078 / validation 359. The test part of the second split is discarded inside `load`; test accuracies are read from `results/final_digits_test_table.csv` and `results/final_digits_test_tables.txt`.
- `svd_compression_full_experiments_26i-8015.ipynb` was not opened or changed. Fashion-MNIST was not run.
- Errors: none.
- Numbers that already existed come out identical: Part A validation accuracy matches the CSV to 4 decimals at every k; the seed-42 network (37 epochs, val acc 0.950, 44 of 64 ranks for 90% weight energy, image energy 0.728 in W's top-10 directions) and the k = 10 data-aware accuracy (0.947) match the Day 2 digits run.

## Printed output
```
python 3.14.0 | numpy 2.5.3 | sklearn 1.9.0 | matplotlib 3.11.1

digits | train (1078, 64) | val (359, 64) | KS [1, 2, 5, 10, 20, 50]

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
✔ A acc (val) = CSV val_mean for Part A to 4 decimals at every k

=== digits: seed 42 network, 37 epochs, val acc 0.950; W is 64x256; ranks for 90% weight energy: 44 of 64 ===
    k  W energy kept  image energy in kept dirs  plain SVD (val)  data-aware SVD (val)
    1          0.082                      0.032            0.217                 0.097
    2          0.147                      0.055            0.429                 0.295
    5          0.302                      0.114            0.819                 0.791
   10          0.463                      0.728            0.947                 0.947
   20          0.646                      0.780            0.953                 0.947
   50          0.946                      0.940            0.953                 0.950
(image energy along all directions of W sums to 1.000)

Comparison (validation; seed-42 network)
dataset     d  image ranks for 90%  weight ranks for 90% (of min(m,n))  image energy in W top-10  full acc (val)  plain k=10 (val)  data-aware k=10 (val)
digits     64                   21                            44 of 64                     0.728           0.950             0.947                  0.947
```

Files written: `results/partA_digits.png`, `results/partA_digits_tables.txt`, `results/digits_vs_fashion_tables.txt`, `results/digits_vs_fashion_lowrank.png`. The last two (digits row only) were deleted after the test, as the task says; the owner's run writes them with both rows.

## Checklist
- ✔ Step 1: notebook created with the given first markdown cell; first code cell has `DATASETS`, `SEED = 42`, imports, `os.makedirs("results", exist_ok=True)` and the version line in the full-experiments format
- ✔ Step 2: `load(dataset)` returns `X_tr, y_tr, X_va, y_va, KS, SIDE` with the full-experiments loading code; Fashion-MNIST keeps only the first 60,000 rows; the digits test part is discarded at once
- ✔ Step 3: Section 2 prints the 80/90/95/99% ranks and the Part A table, runs the consistency checks (all ✔ on digits; the Fashion-only checks run in the owner's run), writes `results/partA_digits.png` and `results/partA_digits_tables.txt`
- ✔ Step 4: Section 3 trains the seed-42 network with the full-experiments settings, prints the per-dataset table and the comparison table, writes the figure and the tables file; the Fashion-only checks (32 epochs, 0.890, 120, 0.073) run in the owner's run
- ✔ Step 5: README Results reordered (Part A core table, Part B unchanged, `COMPARISON_PLACEHOLDER`, Main observations unchanged); new notebook and outputs added to the Files table
- ✔ Run: no errors, all checks ✔

## Change after the owner's first Fashion-MNIST run (6 Dec 2026)
- The owner's run stopped at the Section 2 check "A acc (val) = CSV val_mean for Part A to 4 decimals" for Fashion-MNIST. All other Part A checks passed (ranks for 90% energy = 84; Eckart–Young train MSE = measured, max rel. diff 4.8e-15; every val MSE equal to `results/full_fashion_tables.txt`).
- The only visible difference was at k = 2: 0.514 printed against 0.5135 in the CSV, i.e. one validation image out of 10,000. The digits output of the same code also differed between two runs in the last digits (Eckart–Young rel. diff 7.8e-16 vs 1.0e-15), so the SVD is not bit-identical from run to run; a borderline image can then flip.
- With the owner's approval the check now compares counts of correctly classified validation images and passes when every k is within 1 image of the CSV. Every k that differs is printed with both values, so any difference stays visible.
- Re-tested on digits: no errors, all checks ✔.

## Second change after the owner's Fashion-MNIST run (6 Dec 2026)
- With the one-image tolerance the owner's run still stopped: Part A validation accuracy differed from the CSV at k = 2 (+2 images), 10 (+5), 20 (+2), 100 (+5) and 200 (−1) of 10,000.
- Diagnosis (training and validation data only, nothing written to the repo): the SVD is identical with both loading orders (max difference 0.0), but the logistic regression result depends on the number of CPU threads, because the solver stops at its convergence tolerance. Same code, same data: k = 2 gives 0.5135 with 1 thread and 0.5137 with 4 threads; k = 10 gives 0.7656, 0.7658 and 0.7655 with 1, 2 and 4 threads. Across all settings tried, the largest difference from the CSV was 6 images (k = 50: 0.8377 vs 0.8371).
- With the owner's approval the check now accepts a difference of up to 0.001 (10 of 10,000 images on Fashion-MNIST, 1 of 359 on digits). Every k that differs is printed with both values. The README and paper numbers come from the full-experiments notebook and are not affected.
- Re-tested on digits: no errors, all checks ✔.
