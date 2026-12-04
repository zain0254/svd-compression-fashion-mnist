# Run log · Day 3 · Final test-set evaluation (Section 10), test run on UCI digits

- Date and time (PKT, UTC+5): 2026-12-04 23:40:41 to 23:41:10 (full notebook, 29 s)
- Run on a copy of `svd_compression_full_experiments_26i-8015.ipynb` with `DATASET = "digits"`, executed with the repo folder as working directory, so the Section 10 files were written to `results/`. The repo notebook keeps the owner's Fashion-MNIST outputs in Sections 1–9; its Section 10 cells have no output and `DATASET = "fashion"`.
- Kernel of this test run: `python 3.12.4 | numpy 2.3.5 | sklearn 1.7.2 | matplotlib 3.10.7`. The validation numbers in Sections 1–9 are identical to the Day 2 digits run.
- Data: UCI digits, train 1078 / validation 359 / test 360. This run uses the digits test set only; the Fashion-MNIST test set has not been used.
- Errors: none.

## k* chosen on validation (10a output)
```
Rule: smallest k in KS with mean validation accuracy >= reference - 0.01
Reference: Part A full-pixel 0.958; Part B full-rank network 0.943
method                k*  val acc at k*  stored at k*
Part A                20          0.953             —
plain SVD             10          0.936          0.20
data-aware SVD        10          0.938          0.20
centred DA SVD        10          0.937          0.20
SVD-LLM whitening     10          0.938          0.20
plain + retrain       10          0.934          0.20
```

## Consistency check before testing (10b output)
```
Consistency check (seed 42, k = 10): recomputed vs stored validation accuracy
plain SVD          recomputed 0.9471   stored 0.9471   ✔
data-aware SVD     recomputed 0.9471   stored 0.9471   ✔
centred DA SVD     recomputed 0.9471   stored 0.9471   ✔
SVD-LLM whitening  recomputed 0.9471   stored 0.9471   ✔
plain + retrain    recomputed 0.9443   stored 0.9443   ✔
```

## Section 10 tables (10c output, also in `results/final_digits_test_tables.txt`)
```
Part A test set (single deterministic fit; full-pixel test accuracy 0.956)
    k  recon MSE (test)  A acc (val)  A acc (test)
    0            0.0739            —             —
    1            0.0627        0.357         0.336
    2            0.0530        0.599         0.611
    5            0.0343        0.850         0.811
   10            0.0196        0.936         0.917
   20            0.0082        0.953         0.950
   50            0.0000        0.958         0.953
 full            0.0000        0.958         0.956

Part B over 5 seeds; full-rank network test accuracy: 0.933 ± 0.015 (validation: 0.943 ± 0.008)
    k  stored     plain (val)    plain (test)  data-aware (test)  centred DA (test)  SVD-LLM (test)  plain + retrain (test)
    1    0.02   0.212 ± 0.007   0.209 ± 0.006      0.097 ± 0.000      0.264 ± 0.009   0.097 ± 0.000           0.252 ± 0.029
    2    0.04   0.414 ± 0.018   0.421 ± 0.022      0.269 ± 0.006      0.467 ± 0.038   0.269 ± 0.006           0.511 ± 0.028
    5    0.10   0.726 ± 0.085   0.721 ± 0.088      0.779 ± 0.011      0.823 ± 0.016   0.779 ± 0.011           0.854 ± 0.031
   10    0.20   0.936 ± 0.016   0.923 ± 0.033      0.914 ± 0.025      0.913 ± 0.025   0.914 ± 0.025           0.929 ± 0.024
   20    0.39   0.942 ± 0.009   0.933 ± 0.015      0.932 ± 0.018      0.932 ± 0.018   0.932 ± 0.018           0.929 ± 0.020
   50    0.98   0.944 ± 0.008   0.931 ± 0.016      0.933 ± 0.015      0.933 ± 0.015   0.933 ± 0.015           0.932 ± 0.016

k* chosen on validation (rule above); test accuracy shown only for reporting
method                k*   val acc at k*  test acc at k*  stored at k*
Part A                20           0.953           0.950             —
plain SVD             10   0.936 ± 0.016   0.923 ± 0.033          0.20
data-aware SVD        10   0.938 ± 0.012   0.914 ± 0.025          0.20
centred DA SVD        10   0.937 ± 0.011   0.913 ± 0.025          0.20
SVD-LLM whitening     10   0.938 ± 0.012   0.914 ± 0.025          0.20
plain + retrain       10   0.934 ± 0.013   0.929 ± 0.024          0.20
```

Files written: `results/final_digits_test_tables.txt`, `results/final_digits_test_table.csv`, `results/final_digits_val_vs_test.png`.

## Checklist
- ✔ Step 1: Section 10 markdown added after the last cell, with the k* rule (validation only, fixed before testing)
- ✔ Step 2: Section 10 code added: 10a chooses k* from `A`, `A_full`, `R`, `full_acc`; 10b recomputes seed-42 accuracy at k = 10 for all five Part B methods (all ✔) and raises an error before the test set if any fails; `frozen_retrain_net` added, `frozen_retrain` unchanged; 10c single test pass; 10d writes the tables, CSV and plot
- ✔ Step 3: top cell has the row `| 10 | Final test-set evaluation (run once) |` and the sentence "The test set is used once, in Section 10."
- ✔ Step 4: README rewritten (Question, Method, Results placeholder `RESULTS_TABLE_PLACEHOLDER`, Files, How to run, Reproducibility, References)
- ✔ Run: no errors; 2b ✔ for all five; all three tables printed; three `final_digits_*` files written

## Project completion check
| Promised in | Item | Status | Shown in |
|---|---|---|---|
| Proposal / question | Part A: rank-k image reconstruction and classifier accuracy vs k | ✔ | Notebook Sections 4 and 9; `results/full_fashion_tables.txt`; `results/full_fashion_summary.png` |
| Proposal / question | Part B: rank-k first layer without retraining, accuracy vs k, weight error, storage ratio | ✔ | Notebook Sections 6, 7 and 9 (columns `stored`, `W rel.err`); `results/RUN_LOG_day2_fashion.md` |
| Checkpoint next step | Fashion-MNIST run, k = 1 … 200 | ✔ | `results/RUN_LOG_day1_fashion.md`, `results/RUN_LOG_day2_fashion.md` (KS = 1, 2, 5, 10, 20, 50, 100, 200) |
| Checkpoint next step | Check whether the digits A/B pattern holds at 784 dimensions | ✔ | Notebook Section 8 and the Part B table: on Fashion-MNIST the plain-SVD output error equals the weight error at k = 10 (0.81 vs 0.81), unlike digits (0.35 vs 0.74); data-aware SVD keeps the low output error (0.26) |
| Checkpoint next step | Spectrum and accuracy-vs-k plots | ✔ | `results/full_fashion_summary.png`, `results/full_digits_summary.png` |
| Checkpoint next step | 3–5 seeds | ✔ | 5 seeds (42–46), notebook Section 6 |
| Checkpoint next step | Test set used once, at the end | ✘ | Code in Section 10, tested on digits; single test pass on Fashion-MNIST pending owner's Jupyter run |
| Day 2 plan | SVD-LLM whitening added and compared; theory check | ✔ | Notebook Sections 7 and 7b; `results/RUN_LOG_day2_fashion.md` |
| Day 3 plan | k chosen on validation, single test pass, final tables and figures, README updated | ✘ | Rule, code and README done and tested on digits (Section 10, `results/final_digits_*`); Fashion-MNIST final tables and README results pending owner's Jupyter run |
| Repo | Clean file list, no AI mentions, all figures produced by code | ✔ | Only notebooks, README, requirements, .gitignore and `results/` are tracked; text scan finds no such mention (the README contains the base paper's title only); every figure is written by `plt.savefig` in the notebooks |
