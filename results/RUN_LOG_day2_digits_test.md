# Run log · Day 2 · SVD-LLM whitening, test run on digits

- Date and time (PKT, UTC+5): 2026-12-04, 03:19:02 to 03:19:27 (full notebook, 26 s)
- Notebook: `svd_compression_full_experiments_26i-8015.ipynb`, run with `DATASET = "digits"`; saved afterwards with `DATASET = "fashion"`
- Data: UCI digits, train 1078 / validation 359 / test 360 (test not used). All numbers are validation numbers.
- Fashion-MNIST was not run in this test.

## λ and Cholesky (Section 7 output)
```
SVD-LLM whitening: lambda = 2.531e-04 (1e-6 x mean diag of X^T X); Cholesky succeeded, L is 64x64
```

## Section 7b output (seed-42 network)
```
lambda = 2.531e-04
k=  5  ||L^T(W-W')||^2 = 6197.526871   sum_(i>k) s_i(L^T W)^2 = 6197.526871   rel. diff = 0.0e+00
       ||X(W-W')||^2 + lam||W-W'||^2 = 6197.526871   ||L^T(W-W')||^2 = 6197.526871   rel. diff = 1.5e-16
       ||X_va(W'_SL - W'_DA)|| / ||X_va W|| = 7.8e-08   val acc: SVD-LLM 0.791, data-aware 0.791
k= 10  ||L^T(W-W')||^2 = 2220.280818   sum_(i>k) s_i(L^T W)^2 = 2220.280818   rel. diff = 4.1e-16
       ||X(W-W')||^2 + lam||W-W'||^2 = 2220.280818   ||L^T(W-W')||^2 = 2220.280818   rel. diff = 0.0e+00
       ||X_va(W'_SL - W'_DA)|| / ||X_va W|| = 1.5e-07   val acc: SVD-LLM 0.947, data-aware 0.947
k= 20  ||L^T(W-W')||^2 = 773.199544   sum_(i>k) s_i(L^T W)^2 = 773.199544   rel. diff = 2.9e-16
       ||X(W-W')||^2 + lam||W-W'||^2 = 773.199544   ||L^T(W-W')||^2 = 773.199544   rel. diff = 0.0e+00
       ||X_va(W'_SL - W'_DA)|| / ||X_va W|| = 3.7e-07   val acc: SVD-LLM 0.947, data-aware 0.947
k= 50  ||L^T(W-W')||^2 = 2.146611   sum_(i>k) s_i(L^T W)^2 = 2.146611   rel. diff = 8.3e-16
       ||X(W-W')||^2 + lam||W-W'||^2 = 2.146611   ||L^T(W-W')||^2 = 2.146611   rel. diff = 4.1e-16
       ||X_va(W'_SL - W'_DA)|| / ||X_va W|| = 4.8e-07   val acc: SVD-LLM 0.950, data-aware 0.950
```

## Part B table (Section 9 output)
```
Part B over 5 seeds; full-rank network: 0.943 ± 0.008
    k  stored       plain SVD  data-aware SVD  centred DA SVD  SVD-LLM whiten  plain + retrain  W rel.err  output rel.err  output err (DA)  output err (SL)
    1    0.02   0.212 ± 0.007   0.097 ± 0.000   0.285 ± 0.006   0.097 ± 0.000    0.252 ± 0.018       0.96            0.96             0.56             0.56
    2    0.04   0.414 ± 0.018   0.291 ± 0.004   0.490 ± 0.033   0.291 ± 0.004    0.504 ± 0.031       0.93            0.93             0.48             0.48
    5    0.10   0.726 ± 0.085   0.803 ± 0.012   0.855 ± 0.008   0.803 ± 0.012    0.847 ± 0.018       0.84            0.82             0.30             0.30
   10    0.20   0.936 ± 0.016   0.938 ± 0.012   0.937 ± 0.011   0.938 ± 0.012    0.934 ± 0.013       0.74            0.35             0.19             0.19
   20    0.39   0.942 ± 0.009   0.939 ± 0.010   0.938 ± 0.011   0.939 ± 0.010    0.938 ± 0.015       0.61            0.27             0.11             0.11
   50    0.98   0.944 ± 0.008   0.943 ± 0.008   0.943 ± 0.008   0.943 ± 0.008    0.943 ± 0.010       0.24            0.09             0.01             0.01
```

## Checklist
- ✔ Step 1: item 2s added to the Section 7 markdown; C, λ and L computed once from `X_tr` before the seed loop; `svdllm_whiten(W, k)` added (un-whitening with `solve_triangular`); `R["svdllm"]` and `oerr_sl` filled for every seed and k
- ✔ Step 2: Section 7b added; ‖Lᵀ(W − W')‖²_F matches Σ_{i>k} σᵢ(LᵀW)² (rel. diff ≤ 8.3e-16) and ‖X(W − W')‖²_F + λ‖W − W'‖²_F (rel. diff ≤ 4.1e-16) at k = 5, 10, 20, 50; SVD-LLM and data-aware SVD differ by ≤ 4.8e-07 in relative output on validation images and give the same accuracy
- ✔ Step 3: `SVD-LLM whiten` and `output err (SL)` columns added to the Part B table; `B: SVD-LLM whitening` (x-) and `same, SVD-LLM W_k` (x--) added to the plots (`results/full_digits_summary.png`)
- ✔ Step 4: README Files table updated and References section added
- ✔ Run: no errors, Cholesky succeeded
