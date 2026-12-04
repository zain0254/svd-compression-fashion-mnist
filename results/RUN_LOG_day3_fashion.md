# Run log · Day 3 · Final test-set evaluation on Fashion-MNIST

- Run by the owner in Jupyter, `DATASET = "fashion"`, with Section 10 executed once. Result files written 5 Dec 2026, 00:09 PKT (UTC+5).
- Data split: train 50,000 / validation 10,000 / test 10,000 (official test images, used only in Section 10).
- k\* was chosen from validation accuracy by the rule in Section 10, written and committed (ec2592d) before this run.
- Files: `results/final_fashion_test_tables.txt`, `results/final_fashion_test_table.csv`, `results/final_fashion_val_vs_test.png`.

## Section 10 output
```
Part A test set (single deterministic fit; full-pixel test accuracy 0.841)
    k  recon MSE (test)  A acc (val)  A acc (test)
    0            0.0866            —             —
    1            0.0614        0.276         0.279
    2            0.0461        0.513         0.509
    5            0.0333        0.705         0.700
   10            0.0244        0.766         0.755
   20            0.0187        0.807         0.803
   50            0.0120        0.837         0.827
  100            0.0077        0.851         0.842
  200            0.0041        0.857         0.843
 full            0.0000        0.850         0.841

Part B over 5 seeds; full-rank network test accuracy: 0.889 ± 0.002 (validation: 0.893 ± 0.002)
    k  stored     plain (val)    plain (test)  data-aware (test)  centred DA (test)  SVD-LLM (test)  plain + retrain (test)
    1    0.01   0.177 ± 0.007   0.175 ± 0.005      0.102 ± 0.014      0.214 ± 0.032   0.102 ± 0.014           0.297 ± 0.025
    2    0.01   0.211 ± 0.037   0.210 ± 0.037      0.300 ± 0.032      0.317 ± 0.051   0.300 ± 0.032           0.502 ± 0.023
    5    0.03   0.412 ± 0.023   0.411 ± 0.022      0.607 ± 0.031      0.578 ± 0.035   0.607 ± 0.031           0.748 ± 0.010
   10    0.05   0.544 ± 0.058   0.545 ± 0.061      0.759 ± 0.011      0.773 ± 0.012   0.759 ± 0.011           0.822 ± 0.009
   20    0.10   0.793 ± 0.026   0.785 ± 0.028      0.849 ± 0.006      0.850 ± 0.006   0.849 ± 0.006           0.861 ± 0.006
   50    0.26   0.861 ± 0.016   0.854 ± 0.016      0.883 ± 0.002      0.883 ± 0.002   0.883 ± 0.002           0.883 ± 0.003
  100    0.52   0.887 ± 0.002   0.883 ± 0.002      0.888 ± 0.002      0.888 ± 0.002   0.888 ± 0.002           0.890 ± 0.002
  200    1.04   0.892 ± 0.002   0.888 ± 0.002      0.888 ± 0.002      0.888 ± 0.002   0.888 ± 0.002           0.891 ± 0.001

k* chosen on validation (rule above); test accuracy shown only for reporting
method                k*   val acc at k*  test acc at k*  stored at k*
Part A               100           0.851           0.842             —
plain SVD            100   0.887 ± 0.002   0.883 ± 0.002          0.52
data-aware SVD        50   0.891 ± 0.002   0.883 ± 0.002          0.26
centred DA SVD        50   0.890 ± 0.002   0.883 ± 0.002          0.26
SVD-LLM whitening     50   0.891 ± 0.002   0.883 ± 0.002          0.26
plain + retrain       50   0.888 ± 0.002   0.883 ± 0.003          0.26
```

## Final project completion check
| Promised in | Item | Status | Shown in |
|---|---|---|---|
| Proposal / question | Part A: rank-k image reconstruction and classifier accuracy vs k | ✔ | Sections 4, 9, 10; `full_fashion_tables.txt`, `final_fashion_test_tables.txt` |
| Proposal / question | Part B: rank-k first layer without retraining, accuracy vs k, weight error, storage ratio | ✔ | Sections 6, 7, 9, 10 |
| Checkpoint next step | Fashion-MNIST run, k = 1 … 200 | ✔ | `RUN_LOG_day1_fashion.md`, `RUN_LOG_day2_fashion.md` |
| Checkpoint next step | Check whether the digits A/B pattern holds at 784 dimensions | ✔ | Section 8 and Part B table (it does not hold for plain SVD; data-aware SVD keeps the output error low) |
| Checkpoint next step | Spectrum and accuracy-vs-k plots | ✔ | `full_fashion_summary.png`, `final_fashion_val_vs_test.png` |
| Checkpoint next step | 3–5 seeds | ✔ | 5 seeds (42–46) |
| Checkpoint next step | Test set used once, at the end | ✔ | Section 10, this run |
| Day 2 plan | SVD-LLM whitening added and compared; theory check | ✔ | Sections 7, 7b; `RUN_LOG_day2_fashion.md` |
| Day 3 plan | k chosen on validation, single test pass, final tables and figures, README updated | ✔ | Section 10; `final_fashion_*`; README Results |
| Repo | Clean file list, no AI mentions, all figures produced by code | ✔ | `git ls-files`; text scan; `plt.savefig` in notebooks |
