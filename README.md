# FreeSolv ML — Predicting Hydration Free Energies of Molecules

Machine-learning models that predict the **hydration free energy** of small molecules directly from their chemical structure (SMILES), trained on the [FreeSolv](https://deepchem.readthedocs.io/en/latest/api_reference/moleculenet.html#freesolv-datasets) dataset of 643 experimentally measured compounds.

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="RDKit" src="https://img.shields.io/badge/RDKit-cheminformatics-2C7C3F">
  <img alt="DeepChem" src="https://img.shields.io/badge/DeepChem-MoleculeNet-5A2D82">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green">
</p>

> Research project completed at **Stevens Institute of Technology**.
> Authors: **Ben Greenberg**, Michael Ginsberg, Daksh Bafna, Luke Cozed — using Colab templates from Prof. Pin-Kuang Lai.

---

## Background

**Hydration free energy** describes how favorably a molecule dissolves in water. It's a key quantity in drug discovery — it influences a candidate drug's solubility, oral bioavailability, and ADME (Absorption, Distribution, Metabolism, Excretion) behavior. Measuring it experimentally is slow and expensive, so accurately *predicting* it from structure alone is valuable.

This project asks: **how well can classical ML regressors predict hydration free energy from a molecule's SMILES string?**

## Approach

Molecules are read as [SMILES](https://en.wikipedia.org/wiki/Simplified_molecular-input_line-entry_system) strings and converted into numerical **features** in two different ways, each in its own script:

| Script | Featurization | Description |
|--------|---------------|-------------|
| [`freesolv_descriptors.py`](freesolv_descriptors.py) | **RDKit descriptors** (~200, continuous) | Physical/chemical properties — molecular weight, valence electrons, polarity, etc. |
| [`freesolv_fingerprints.py`](freesolv_fingerprints.py) | **Avalon fingerprints** (1024-bit, binary) | Presence/absence of molecular substructures encoded as 1s and 0s. |

Both pipelines follow the same workflow:

1. **Load data** — FreeSolv is loaded through DeepChem's MoleculeNet (`dc.molnet.load_freesolv`) and split into train/test sets.
2. **Featurize** — SMILES are turned into descriptors or fingerprints with RDKit.
3. **Screen models** — [LazyPredict](https://github.com/shankarpandala/lazypredict)'s `LazyRegressor` rapidly benchmarks dozens of regressors to find the strongest performers.
4. **Train final models** — the best performers (`HistGradientBoostingRegressor`, `ExtraTreesRegressor`) are trained and tuned.
5. **Evaluate** — predictions are scored with **R²** and visualized as predicted-vs-observed scatter plots.

## Results

Both featurization strategies produce regressors that closely track the experimental hydration free energies, with gradient boosting (`HistGradientBoostingRegressor`) as the strongest single model. On the held-out test set:

| Featurization | Model | Test R² |
|---------------|-------|:-------:|
| RDKit descriptors (~200, continuous) | HistGradientBoostingRegressor | **0.878** |
| Avalon fingerprints (1024-bit, binary) | HistGradientBoostingRegressor | **0.845** |

The continuous physicochemical **descriptors** edged out the binary **fingerprints**, explaining ~88% of the variance in hydration free energy from structure alone.

| Descriptors — Test Set | Fingerprints — Test Set |
|:---:|:---:|
| ![Predicted vs observed, descriptors](assets/results_descriptors.png) | ![Predicted vs observed, fingerprints](assets/results_fingerprints.png) |

*Predicted vs. observed hydration free energies; the dashed line is the ideal 1:1 fit.*

The full write-up — methodology, code walkthrough, and discussion — is in [`docs/FreeSolv-ML-Presentation.pdf`](docs/FreeSolv-ML-Presentation.pdf).

## Running it

```bash
pip install -r requirements.txt

python freesolv_descriptors.py     # RDKit descriptor model
python freesolv_fingerprints.py    # Avalon fingerprint model
```

> The scripts were originally written as Google Colab notebooks; the first lines install the chemistry packages (`deepchem`, `rdkit`, `lazypredict`), which are also captured in `requirements.txt`.

## Tech Stack

- **Cheminformatics:** RDKit, DeepChem (MoleculeNet / FreeSolv)
- **ML:** scikit-learn (HistGradientBoosting, ExtraTrees), LazyPredict
- **Data & viz:** pandas, NumPy, Matplotlib, seaborn

## Future Directions

- Graph-based models (Uni-Mol, GLAM) for richer molecular representations.
- Extending hydration-free-energy prediction to environmental use cases — pollutant behavior in water, water-resistant material design.
- Integrating PubChem compound IDs for faster dataset updates.

## License

Released under the MIT License — see [`LICENSE`](LICENSE).
