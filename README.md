<div align="center">

# Artificial Inductive Bias

**Learning to generate from scarce data**

[![Paper](https://img.shields.io/badge/Paper-2025-24476e)](https://doi.org/10.1016/j.neucom.2025.131122) [![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-218653)](LICENSE)

<img src="docs/overview.svg" alt="Artificial Inductive Bias: conceptual workflow of the published method" width="100%">

[Paper](https://doi.org/10.1016/j.neucom.2025.131122) · [Getting started](#getting-started) · [Data and reproducibility](#data-and-reproducibility) · [Citation](#citation)

</div>

## Overview

An experimental framework that injects informative inductive biases into deep generative models under limited data availability. It evaluates pretraining, model averaging, MAML and domain-randomized search, using statistical divergence and downstream task utility.

### What's included

- Scripts for preprocessing and generative-model experiments.
- Comparison of four strategies for constructing an inductive bias.
- Saved result tables and plots.

## Getting started

The original/current documented Python environment is **3.9**. The original documentation targets Ubuntu/Linux.

```bash
git clone https://github.com/Patricia-A-Apellaniz/low_sample_data_generator.git
cd low_sample_data_generator
python -m venv .venv
source .venv/bin/activate  # Linux/macOS; on Windows use .venv\\Scripts\\activate
python -m pip install -r requirements.txt
```

The historical file mixes pinned and unpinned libraries. Direct imports also require PyTorch, joblib and SciPy; exact compatible versions have not been independently established. The commands below document the workflow; they are not a claim that the current environment has been independently tested.

## Running the experiments

Configure paths, models, sample sizes and experimental settings in `main.py`.

```bash
python data/preprocess_data.py
python main.py
```

Preprocessing may download public benchmark datasets. Review the data setup before training; existing results are under `results/`.

## Data and reproducibility

The article describes experiments on public tabular benchmarks, including [Adult](https://archive.ics.uci.edu/dataset/2/adult), [Letter Recognition](https://archive.ics.uci.edu/dataset/59/letter+recognition), and the additional [Online News Popularity](https://archive.ics.uci.edu/dataset/332/online+news+popularity) and [KDD Cup 1999](https://archive.ics.uci.edu/dataset/130/kdd+cup+1999+data) benchmarks. The UCI catalogue currently lists Letter Recognition, Online News Popularity and KDD Cup 1999 under CC BY 4.0; retain dataset attribution and verify the precise copies used. See the article's dataset section and appendices for the complete list.

- Cite the original data providers as well as the publication. Public availability is not a blanket right to redistribute data or pretrained artifacts.
- Dataset-specific licenses, consent conditions and access restrictions remain applicable. The repository software license does not override them.
- Keep experiment configurations, random seeds, package versions and the Git commit used for a run (e.g. `git rev-parse HEAD`). Save the installed environment with `python -m pip freeze` after confirming the scripts work.
- No paper-specific Git tag or archival software DOI has been established by this documentation update; cite the publication DOI and record the precise Git commit used. Existing saved models and results are provided where available. Treat regeneration and comparison against the published results as separate verification steps.

[Medical application and validation](https://github.com/Patricia-A-Apellaniz/medical_low_sample_generator) extends this line of work. See the [preprint](https://arxiv.org/abs/2407.03080).

## Citation

Patricia A. Apellániz, Ana Jiménez, Borja Arroyo Galende, Juan Parras, Santiago Zazo (2025). *Artificial inductive bias for synthetic tabular data generation in data-scarce scenarios.* Neurocomputing, 652, 131122. [DOI: 10.1016/j.neucom.2025.131122](https://doi.org/10.1016/j.neucom.2025.131122).

```bibtex
@article{apellaniz2025lowsampledatagenerator,
  title = {Artificial inductive bias for synthetic tabular data generation in data-scarce scenarios},
  author = {Apellániz, Patricia A. and Jiménez, Ana and Arroyo Galende, Borja and Parras, Juan and Zazo, Santiago},
  journal = {Neurocomputing},
  year = {2025},
  volume = {652},
  pages = {131122},
  doi = {10.1016/j.neucom.2025.131122}
}
```

Machine-readable citation metadata: [CITATION.cff](CITATION.cff).

## License

The repository's original software is distributed under the [MIT License](LICENSE), subject to any separate terms governing third-party materials.

## Contact

Patricia A. Apellániz · [Research website](https://patricia-a-apellaniz.github.io/) · [patricia.alonsod@upm.es](mailto:patricia.alonsod@upm.es)
