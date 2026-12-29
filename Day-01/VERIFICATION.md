# Day 1 verification

## Scope

- Source inventory: three private slide decks (48, 200 and 31 pages respectively), 11 handwritten-note photos, supplied schedule. Deck text and representative page visuals were reviewed; no original files are included.
- ML and generative notes follow the handwritten topic sequence. CV prioritizes transferable foundations; world models and architecture context are marked as supplementary deck context, not confirmed coverage.
- All examples and plots are synthetic or hand-defined. No real scientific dataset or large neural/generative model was trained.
- Equations and worked numerical examples were checked; primary reference titles and links were checked through web retrieval.
- Governance is summarized at the conceptual level; legal deadlines and current legal obligations were not independently verified and are not asserted.
- Author approved the Day 1 materials for public GitHub publication on 29 December 2026.

## Reproduce

Run from the repository root:

    python -m pip install -r requirements.txt
    python tests/run_notebooks.py

The test runner extracts standard Python cells from each notebook and executes them in order in its own fresh Python process with a noninteractive plotting backend. This tests executable cells, assertions and figure generation; it is not a live Colab/Jupyter UI test. The notebooks follow nbformat 4 with code and Markdown cells and use NumPy and Matplotlib only.

Executed locally with Python 3.12.16, NumPy 2.3.5, Matplotlib 3.10.8, seed 20261228.

## Test results

| Notebook | Code cells | Status | Checks |
| --- | ---: | --- | --- |
| 01 | 6 | PASS | Vectorized prediction, uncertainty scaling, least squares agreement, softmax normalization, XOR truth table |
| 02 | 6 | PASS | Constant-field filtering, periodic equivariance, batch normalization, finite-difference gradient agreement, contrastive loss |
| 03 | 5 | PASS | KL divergence, latent sample statistics, forward-noising mean/variance, causal masking and attention normalization |

All nine exported figures were inspected visually. All 17 Python code cells executed without error. Numerical demonstrations test specific examples, not universal model performance. No outputs are embedded in notebook JSON; rerun to inspect outputs in Colab.

## Selected synthetic results

- Spring simulation: true parameter 18 N/m; estimated stiffness 18.046 N/m, offset 0.213 N, held-out RMSE 0.109 N. Gradient descent agreed with least squares.
- Polynomial simulation: degree 3 selected by validation (degree 1, 3, 15 compared); test MSE 0.0418.
- Vision: periodic translation equivariance discrepancy was 0; gradient vector [-12, -6, -2, -2] agreed with finite differences.
- Diffusion toy process: 30-step scalar empirical mean 0.784 versus theoretical 0.791, variance 0.851 versus theoretical 0.844.

These are results of executed educational simulations, not observed measurements or results from the lectures.
