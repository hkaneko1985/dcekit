# Demo: Rank-TS, Reg-TS, and Hybrid-TS for Reaction Optimization

This repository provides a Jupyter Notebook for interactive Bayesian optimization of reaction conditions using:

- **Rank-TS:** ranking-based surrogate with Thompson sampling.
- **Reg-TS:** Gaussian-process regression with Thompson sampling.
- **Hybrid-TS:** iterative switching between Rank-TS and Reg-TS.

All three modes were checked against the corresponding research implementations using matching initial observations and settings.

## Files

```text
Demo_Hybrid_TS.ipynb
Demo_Direct_Arylation_conditions.csv
Demo_Direct_Arylation_initial_observations.csv
Demo_update_template.csv
Direct_Arylation.xlsx
README.md
```

- `conditions.csv`: candidate conditions and numeric features (actual filename above).
- `initial_observations.csv`: fixed initial `index,yield` observations (actual filename above).
- `update_template.csv`: generated template for entering experimental yields (actual filename above).
- `Direct_Arylation.xlsx`: optional reference data; not read by the notebook.

## Requirements

Python, Jupyter, NumPy, pandas, SciPy, scikit-learn, and Matplotlib.

```bash
python -m pip install jupyterlab numpy pandas scipy scikit-learn matplotlib
```

## Usage

1. Place the notebook and CSV files in the same directory.
2. In the **User settings** cell, select `MODE = "rank"`, `"reg"`, or `"hybrid"` and review `SEED`, `BATCH_SIZE`, and file paths.
3. Run the notebook through **Initialize or resume campaign**, then **Propose next batch**.
4. Perform the proposed experiments and enter all yields in `Demo_update_template.csv` without changing the other columns.
5. Run **Update observations**, then repeat from step 3 for the next batch.

The notebook uses **Thompson sampling only** (`USE_TS = True`, `ACQ_FUNC = "TS"` are fixed algorithm settings). In Hybrid mode, `HYBRID_INITIAL`, `HYBRID_START_ROUND`, and `HYBRID_BLOCK_SIZE` control surrogate switching. Both Rank and Reg kernels are selected once from the initial observations and then fixed.

## Resume and reproducibility

Campaign files, including observations, proposal history, kernels, and RNG states, are saved under `Demo_outputs/` by default. To resume, keep this directory and rerun with the same settings. **For a new mode or independent run, use a fresh output directory** (or archive/remove the old one).

For comparison with research runs, the candidate data, initial observation **order**, seed, settings, and experimental yields must match. Package versions may also affect numerical results.
