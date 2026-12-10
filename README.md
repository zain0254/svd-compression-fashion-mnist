# Rank-k SVD Compression of Images and Neural-Network Weights

Semester project, Mathematical and Statistical Foundations for Data Science & Computational Intelligence (Fall 2026).
Muhammad Zain Hassan, 26i-8015, MSDS Section 1A.

## Question
How does the retained rank k change reconstruction error and classification accuracy when SVD is applied
(A) to the images and (B) to the first-layer weights of a small trained network?

## Method
- **Part A:** SVD of the centred training images, rank-k reconstruction, and logistic regression on the k SVD features.
- **Part B:** a 784→256→10 network (`MLPClassifier`, 5 seeds), with its first layer replaced by a rank-k matrix and no retraining, by four methods:
  - plain SVD of the weights;
  - data-aware SVD (best rank-k fit to the layer's output on training images);
  - centred data-aware SVD (the same fit on centred images, with the mean moved into the bias);
  - SVD-LLM truncation-aware whitening (base paper).
- **Separate check:** plain SVD followed by frozen retraining of the other layers, with the first layer kept at rank k.

## Results (Fashion-MNIST)
Validation selects k; the test set (10,000 official test images) is used once. Full numbers: `results/final_fashion_test_tables.txt`.

### Part A: images (core)

| k | Energy kept | Recon. MSE (test) | A acc. (val) | A acc. (test) |
|---|---|---|---|---|
| 5 | 0.616 | 0.0333 | 0.705 | 0.700 |
| 10 | 0.720 | 0.0244 | 0.766 | 0.755 |
| 20 | 0.785 | 0.0187 | 0.807 | 0.803 |
| 50 | 0.863 | 0.0120 | 0.837 | 0.827 |
| 100 | 0.912 | 0.0077 | 0.851 | 0.842 |
| 200 | 0.954 | 0.0041 | 0.857 | 0.843 |

Full-pixel logistic regression: 0.841 (test). Energy kept from `results/full_fashion_tables.txt`; the other columns from `results/final_fashion_test_tables.txt`.

90% of the image energy lies in 84 of 784 directions.

### Part B: network weights

**Rank k\* chosen on validation** (smallest k with mean validation accuracy ≥ full − 0.01), with test accuracy at that k:

| Method | k\* | Stored / original | Validation acc. | Test acc. |
|---|---|---|---|---|
| Part A: logistic regression on k SVD features | 100 | — | 0.851 | 0.842 |
| Part B: plain SVD | 100 | 0.52 | 0.887 ± 0.002 | 0.883 ± 0.002 |
| Part B: data-aware SVD | 50 | 0.26 | 0.891 ± 0.002 | 0.883 ± 0.002 |
| Part B: centred data-aware SVD | 50 | 0.26 | 0.890 ± 0.002 | 0.883 ± 0.002 |
| Part B: SVD-LLM whitening | 50 | 0.26 | 0.891 ± 0.002 | 0.883 ± 0.002 |
| Check: plain SVD + frozen retraining | 50 | 0.26 | 0.888 ± 0.002 | 0.883 ± 0.003 |

References: full-pixel logistic regression 0.841 (test); full-rank network 0.889 ± 0.002 (test), 0.893 ± 0.002 (validation). Part B values are mean ± sd over 5 seeds.

**Test accuracy at small k (Part B, mean over 5 seeds):**

| k | Stored / original | Plain SVD | Data-aware SVD | Centred data-aware SVD | SVD-LLM whitening |
|---|---|---|---|---|---|
| 5 | 0.03 | 0.411 | 0.607 | 0.578 | 0.607 |
| 10 | 0.05 | 0.545 | 0.759 | 0.773 | 0.759 |
| 20 | 0.10 | 0.785 | 0.849 | 0.850 | 0.849 |

### Digits vs Fashion-MNIST

Same code on both datasets, seed-42 network, validation only (`results/digits_vs_fashion_tables.txt`, `results/digits_vs_fashion_lowrank.png`).

| Dataset | d | Image ranks for 90% | Weight ranks for 90% | Image energy in W's top-10 directions | Full acc. (val) | Plain SVD k = 10 (val) | Data-aware SVD k = 10 (val) |
|---|---|---|---|---|---|---|---|
| digits | 64 | 21 | 44 of 64 | 0.728 | 0.950 | 0.947 | 0.947 |
| Fashion-MNIST | 784 | 84 | 120 of 256 | 0.073 | 0.890 | 0.541 | 0.785 |

On both datasets the first-layer weights are not low-rank. On digits, 0.728 of the image energy falls in W's top-10 directions, so plain rank-10 SVD keeps almost full accuracy. On Fashion-MNIST only 0.073 does, so plain rank-10 SVD loses most of the accuracy, while data-aware SVD, which picks directions from the images, keeps much more.

**Main observations**
- The images need 84 of 784 ranks for 90% of their energy; the first-layer weights need 120 of 256.
- Plain SVD needs k = 100 (52% of the weights) to stay within 0.01 of full validation accuracy; the data-aware methods need k = 50 (26%).
- SVD-LLM whitening and data-aware SVD give the same accuracy at every k: both find the best rank-k fit to the layer output X W. The theory check (Section 7b) holds to about 1e-15.
- Above k ≈ 193 a rank-k layer stores more numbers than the full layer (stored / original > 1 at k = 200).

## Files
| File | Contents |
|---|---|
| `svd_compression_full_experiments_26i-8015.ipynb` | Full experiments: Parts A and B, Eckart–Young check, plain vs data-aware SVD, SVD-LLM truncation-aware whitening and theory check, frozen retraining, weight error vs error on real inputs, 5 seeds, final test-set evaluation (Section 10) |
| `svd_compression_checkpoint_26i-8015.ipynb` | Feasibility checkpoint version (Parts A and B only) |
| `svd_compression_paper_figures_26i-8015.ipynb` | Paper figures: Part A in detail (spectrum, Eckart–Young error curve, reconstruction error, classifier accuracy) and digits vs Fashion-MNIST comparison of the first-layer weights; uses no test data |
| `results/full_{dataset}_summary.png` | Spectrum, accuracy vs k, weight error vs error on real inputs (validation) |
| `results/full_{dataset}_reconstructions.png` | Validation images rebuilt at several k |
| `results/full_{dataset}_eigen_images.png` | Top 8 singular vectors shown as images |
| `results/full_fashion_tables.txt` | All printed validation tables from the Fashion-MNIST run |
| `results/checkpoint_digits_summary.png` | Spectrum and accuracy vs k (checkpoint notebook, UCI digits) |
| `results/final_{dataset}_test_tables.txt` | Section 10 tables: Part A test, Part B test, k* chosen on validation |
| `results/final_{dataset}_test_table.csv` | Section 10 results, one row per (method, k): validation and test mean and sd |
| `results/final_{dataset}_val_vs_test.png` | Validation vs test accuracy against k |
| `results/partA_{dataset}.png` | Part A figure: image spectrum, reconstruction error (Eckart–Young vs measured), classifier accuracy vs k |
| `results/partA_{dataset}_tables.txt` | Part A tables and consistency checks (paper-figures notebook) |
| `results/digits_vs_fashion_tables.txt` | Digits vs Fashion-MNIST: weight rank, image energy in W's top-k directions, rank-k accuracy |
| `results/digits_vs_fashion_lowrank.png` | Digits vs Fashion-MNIST figure: image energy share and accuracy kept vs k |
| `results/RUN_LOG_day1_fashion.md` | Day 1 run log: full experiments on Fashion-MNIST (validation) |
| `results/RUN_LOG_day2_digits_test.md` | Day 2 run log: SVD-LLM whitening, test run on UCI digits |
| `results/RUN_LOG_day2_fashion.md` | Day 2 run log: SVD-LLM whitening on Fashion-MNIST (validation) |
| `results/RUN_LOG_day3_digits_test.md` | Day 3 run log: Section 10 test run on UCI digits, project completion check |
| `results/RUN_LOG_day3_fashion.md` | Day 3 run log: single test-set pass on Fashion-MNIST, final completion check |
| `results/RUN_LOG_day4_digits_test.md` | Day 4 run log: paper-figures notebook, test run on UCI digits |
| `results/RUN_LOG_day4_fashion.md` | Day 4 run log: paper-figures notebook on digits and Fashion-MNIST (Part A figures, digits vs Fashion-MNIST) |
| `requirements.txt` | Python packages |
| `.gitignore` | Files kept out of the repository (data caches, exports) |

`{dataset}` is `fashion` or `digits`.

## Run in Google Colab
Each notebook runs top to bottom in Colab (**Runtime → Run all**); its first code cell fetches the repository and scikit-learn 1.9+.
- Full experiments (all Part B numbers, Part A test numbers, final test-set evaluation): [open in Colab](https://colab.research.google.com/github/zain0254/svd-compression-fashion-mnist/blob/main/svd_compression_full_experiments_26i-8015.ipynb)
- Paper figures (Part A figure, Eckart–Young error curve, digits vs Fashion-MNIST): [open in Colab](https://colab.research.google.com/github/zain0254/svd-compression-fashion-mnist/blob/main/svd_compression_paper_figures_26i-8015.ipynb)

## How to run
1. `pip install -r requirements.txt`
2. Open the full-experiments notebook and set `DATASET = "fashion"` (Fashion-MNIST from OpenML, 50k/10k/10k split) or `"digits"` (UCI digits, 60/20/20 split).
3. Run all cells. CPU only. Digits takes seconds; Fashion-MNIST takes about 25 minutes (the 5-seed network training is the slow part).
4. Section 10 evaluates the test set; run it once.

## Reproducibility
- Seeds 42–46 for the network, 42 for splits and classifiers.
- Splits: Fashion-MNIST first 50,000 training images / next 10,000 for validation / the 10,000 official test images; UCI digits 60/20/20, stratified.
- The mean and every SVD are fitted on training data only.
- The reported rank k* for each method is chosen from validation accuracy only, with a rule fixed before testing (Section 10).
- The test set is used in a single pass, in Section 10.
- Reproduction check (10 Dec 2026): a fresh clone on a second machine (scikit-learn 1.9.1) reproduced every Part B number exactly; Part A logistic-regression accuracies moved by at most 0.0008 (8 of 10,000 images).

## References
- X. Wang, Y. Zheng, Z. Wan, M. Zhang, "SVD-LLM: Truncation-aware Singular Value Decomposition for Large Language Model Compression", ICLR 2025.
- H. Xiao, K. Rasul, R. Vollgraf, "Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms", arXiv:1708.07747, 2017.
