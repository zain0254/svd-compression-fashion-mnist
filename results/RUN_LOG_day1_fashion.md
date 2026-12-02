# Run log · Day 1 · Fashion-MNIST (validation results)

## Run
- Notebook: `svd_compression_full_experiments_26i-8015.ipynb` with `DATASET = "fashion"`
- Started: 2026-12-03 03:22:03 PKT (UTC+5)
- Finished: 2026-12-03 03:45:00 PKT (UTC+5)
- Runtime of the full notebook: 22 min 57 s (1377 s)
- Kernel exit status: 0

## Versions (first cell output)
```
python 3.14.0 | numpy 2.5.3 | sklearn 1.9.0 | matplotlib 3.11.1
```

## Data split (train / validation / test)
```
train (50000, 784) | val (10000, 784) | test (10000, 784) (test not used)
```
Train = first 50,000 rows of the OpenML Fashion-MNIST training part, validation = rows 50,000–59,999, test = the 10,000 official test images (not used).

## Network training (Section 6 output)
```
seed 42: 32 epochs, val acc 0.890, 103.4 s
seed 43: 47 epochs, val acc 0.892, 147.9 s
seed 44: 39 epochs, val acc 0.894, 142.2 s
seed 45: 42 epochs, val acc 0.895, 116.0 s
seed 46: 29 epochs, val acc 0.893, 94.2 s
W shape (784, 256) | ranks for 90% weight energy (seed 42): 120 of 256
```

## Eckart–Young check (Section 3 output)
```
k=  5  ||Xc-Xk||^2 = 1308167.731358   sum_(i>k) s_i^2 = 1308167.731358   rel. diff = 0.0e+00
k= 10  ||Xc-Xk||^2 = 954894.860512   sum_(i>k) s_i^2 = 954894.860512   rel. diff = 1.2e-16
k= 20  ||Xc-Xk||^2 = 732687.410621   sum_(i>k) s_i^2 = 732687.410621   rel. diff = 3.2e-16
```

## Weight energy vs image energy (Section 8 output)
```
    k  W energy kept  image energy in kept dirs
    1          0.055                      0.002
    2          0.101                      0.005
    5          0.221                      0.021
   10          0.352                      0.073
   20          0.515                      0.148
   50          0.731                      0.427
  100          0.869                      0.576
  200          0.978                      0.709
(image energy along all directions of W sums to 0.755; W is 784x256)
```

## Main validation tables (Section 9 output, copied from the notebook)
```
Part A (single deterministic fit)
    k  expl.var  recon MSE   A acc
    0     0.000     0.0872       —
    1     0.290     0.0617   0.276
    2     0.468     0.0463   0.513
    5     0.616     0.0335   0.705
   10     0.720     0.0244   0.766
   20     0.785     0.0187   0.807
   50     0.863     0.0120   0.837
  100     0.912     0.0077   0.851
  200     0.954     0.0041   0.857
 full     1.000     0.0000   0.850

Part B over 5 seeds; full-rank network: 0.893 ± 0.002
    k  stored       plain SVD  data-aware SVD  centred DA SVD  plain + retrain  W rel.err  output rel.err  output err (DA)
    1    0.01   0.177 ± 0.007   0.099 ± 0.015   0.219 ± 0.035    0.299 ± 0.026       0.97            0.99             0.69
    2    0.01   0.211 ± 0.037   0.301 ± 0.033   0.320 ± 0.052    0.504 ± 0.020       0.95            0.97             0.55
    5    0.03   0.412 ± 0.023   0.616 ± 0.028   0.590 ± 0.033    0.757 ± 0.013       0.89            0.92             0.38
   10    0.05   0.544 ± 0.058   0.768 ± 0.010   0.782 ± 0.010    0.831 ± 0.010       0.81            0.81             0.26
   20    0.10   0.793 ± 0.026   0.858 ± 0.006   0.859 ± 0.006    0.869 ± 0.006       0.70            0.66             0.17
   50    0.26   0.861 ± 0.016   0.891 ± 0.002   0.890 ± 0.002    0.888 ± 0.002       0.52            0.41             0.09
  100    0.52   0.887 ± 0.002   0.893 ± 0.002   0.893 ± 0.002    0.894 ± 0.001       0.35            0.21             0.04
  200    1.04   0.892 ± 0.002   0.893 ± 0.002   0.893 ± 0.002    0.896 ± 0.002       0.13            0.07             0.01
```

## Warnings and errors during the run
None shown in the notebook outputs (the notebook filters Python warnings with `warnings.filterwarnings("ignore")`).

Figures: `results/full_fashion_summary.png`, `results/full_fashion_reconstructions.png`, `results/full_fashion_eigen_images.png`.
All printed tables: `results/full_fashion_tables.txt`.

## Re-run in Jupyter (3 Dec 2026, about 03:52-04:15 PKT)
The full notebook was run a second time in Jupyter on the same laptop. All accuracies, errors, ranks and tables are identical to the run above; only the training times differ (seed 42: 117.5 s, 43: 173.9 s, 44: 144.7 s, 45: 138.0 s, 46: 101.0 s).
