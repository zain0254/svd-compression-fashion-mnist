# Run log · Day 2 · SVD-LLM whitening on Fashion-MNIST (validation results)

- Run by the owner in Jupyter on 4 Dec 2026 (notebook saved 04:16 PKT, UTC+5); committed 04:36 PKT.
- Notebook: `svd_compression_full_experiments_26i-8015.ipynb` with `DATASET = "fashion"`; 12 code cells, all with output, 0 errors.
- Data split: train 50,000 / validation 10,000 / test 10,000 (test not used).
- All numbers that existed on Day 1 (Part A, Eckart–Young, network epochs and accuracies, Part B columns) are identical to `RUN_LOG_day1_fashion.md`. Only training times differ.

## λ and Cholesky (Section 7 output)
```
SVD-LLM whitening: lambda = 1.030e-02 (1e-6 x mean diag of X^T X); Cholesky succeeded, L is 784x784
done in 351.6 s
```

## Section 7b output (seed-42 network)
```
lambda = 1.030e-02
k=  5  ||L^T(W-W')||^2 = 10781538.482203   sum_(i>k) s_i(L^T W)^2 = 10781538.482203   rel. diff = 3.5e-16
       ||X(W-W')||^2 + lam||W-W'||^2 = 10781538.482203   ||L^T(W-W')||^2 = 10781538.482203   rel. diff = 1.7e-16
       ||X_va(W'_SL - W'_DA)|| / ||X_va W|| = 3.0e-08   val acc: SVD-LLM 0.574, data-aware 0.574
k= 10  ||L^T(W-W')||^2 = 4902427.601319   sum_(i>k) s_i(L^T W)^2 = 4902427.601319   rel. diff = 0.0e+00
       ||X(W-W')||^2 + lam||W-W'||^2 = 4902427.601319   ||L^T(W-W')||^2 = 4902427.601319   rel. diff = 1.9e-16
       ||X_va(W'_SL - W'_DA)|| / ||X_va W|| = 1.2e-07   val acc: SVD-LLM 0.785, data-aware 0.785
k= 20  ||L^T(W-W')||^2 = 2004462.607468   sum_(i>k) s_i(L^T W)^2 = 2004462.607468   rel. diff = 8.1e-16
       ||X(W-W')||^2 + lam||W-W'||^2 = 2004462.607468   ||L^T(W-W')||^2 = 2004462.607468   rel. diff = 1.2e-16
       ||X_va(W'_SL - W'_DA)|| / ||X_va W|| = 1.9e-07   val acc: SVD-LLM 0.863, data-aware 0.863
k= 50  ||L^T(W-W')||^2 = 497078.526283   sum_(i>k) s_i(L^T W)^2 = 497078.526283   rel. diff = 9.4e-16
       ||X(W-W')||^2 + lam||W-W'||^2 = 497078.526283   ||L^T(W-W')||^2 = 497078.526283   rel. diff = 4.7e-16
       ||X_va(W'_SL - W'_DA)|| / ||X_va W|| = 4.3e-07   val acc: SVD-LLM 0.888, data-aware 0.888
```

## Part B table (Section 9 output)
```
Part B over 5 seeds; full-rank network: 0.893 ± 0.002
    k  stored       plain SVD  data-aware SVD  centred DA SVD  SVD-LLM whiten  plain + retrain  W rel.err  output rel.err  output err (DA)  output err (SL)
    1    0.01   0.177 ± 0.007   0.099 ± 0.015   0.219 ± 0.035   0.099 ± 0.015    0.299 ± 0.026       0.97            0.99             0.69             0.69
    2    0.01   0.211 ± 0.037   0.301 ± 0.033   0.320 ± 0.052   0.301 ± 0.033    0.504 ± 0.020       0.95            0.97             0.55             0.55
    5    0.03   0.412 ± 0.023   0.616 ± 0.028   0.590 ± 0.033   0.616 ± 0.028    0.757 ± 0.013       0.89            0.92             0.38             0.38
   10    0.05   0.544 ± 0.058   0.768 ± 0.010   0.782 ± 0.010   0.768 ± 0.010    0.831 ± 0.010       0.81            0.81             0.26             0.26
   20    0.10   0.793 ± 0.026   0.858 ± 0.006   0.859 ± 0.006   0.858 ± 0.006    0.869 ± 0.006       0.70            0.66             0.17             0.17
   50    0.26   0.861 ± 0.016   0.891 ± 0.002   0.890 ± 0.002   0.891 ± 0.002    0.888 ± 0.002       0.52            0.41             0.09             0.09
  100    0.52   0.887 ± 0.002   0.893 ± 0.002   0.893 ± 0.002   0.893 ± 0.002    0.894 ± 0.001       0.35            0.21             0.04             0.04
  200    1.04   0.892 ± 0.002   0.893 ± 0.002   0.893 ± 0.002   0.893 ± 0.002    0.896 ± 0.002       0.13            0.07             0.01             0.01
```

## What the run shows
- The theory check holds at every k tested: ‖Lᵀ(W − W')‖²_F equals Σ_(i>k) σᵢ(LᵀW)² (relative difference ≤ 9.4e-16), and equals ‖X(W − W')‖²_F + λ‖W − W'‖²_F.
- SVD-LLM whitening and data-aware SVD give the same mean ± sd validation accuracy at every k (to 3 decimals), and the same seed-42 accuracy at k = 5, 10, 20, 50; their outputs on validation images differ by at most 4.3e-07 relative.
