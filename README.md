# Thompson Sampling Article
This repository contains the code and analysis supporting our scientific article "Demonstrating the Effectiveness of Thompson Sampling for Multi-Reaction Combinatorial Chemical Compound Spaces at the Billion-Molecule Scale".

![Abstract](img/png/Abstract_TS.png)

## Abstract

Make-on-demand chemical libraries now span trillions of synthetically accessible molecules, rendering exhaustive virtual screening computationally intractable. Thompson Sampling offers a principled probabilistic alternative, yet its effectiveness in multi-reaction combinatorial spaces at the billion-molecule scale has not been systematically established. Herein, we deploy Thompson Sampling on Chemspace Freedom Space 3.0 (9.4 billion molecules) and Enamine REAL Space (version 2025.1, 70.6 billion molecules), and introduce a parallel load-balancing strategy that mitigates the workload heterogeneity inherent in multi-reaction synthon-based spaces, thereby reducing screening time by up to 23.3-fold in a 200-core environment. 

Across regression and classification scoring functions, the algorithm consistently recovers more than 98% of top-scoring molecules by evaluating only 0.1% of the compound space. In a virtual screening simulation using the Enamine REAL Space, Thompson Sampling identified 11.9 times more high-probability hits than random enumeration of 5 billion compounds. Distributional analysis further demonstrates that the Search stage actively enriches the sampled population toward desired physicochemical properties, as shown by cLogP and molecular weight. These results establish Thompson Sampling as a practical, model-agnostic framework for next-generation virtual screening pipelines operating at the billion-molecule scale.

The article is published at `doi`: [doi.org/PLACEHOLDER](doi.org/PLACEHOLDER)

## Data

The data required to reproduce plots is archived on `zenodo`: [zenodo.org/PLACEHOLDER](zenodo.org/PLACEHOLDER)

After downloading, extract the archive at the same level as the README.md file:

```bash
cd Thompson_Sampling_Article/
tar -xzvf data.tar.gz
```

## Environment

A [conda](https://docs.conda.io/) environment with all required dependencies is provided. Python 3.12 is recommended.

```bash
conda env create -f environment.yml
conda activate thompson-sampling-plots
```

## Citation

If you use this code or data in your research, please cite our paper:

> Zhadovets et al. (2025). *Demonstrating the Effectiveness of Thompson Sampling for Multi-Reaction Combinatorial Chemical Compound Spaces at the Billion-Molecule Scale*. doi: [doi.org/PLACEHOLDER](doi.org/PLACEHOLDER)

```bibtex
@article{PLACEHOLDER,
  title   = {Demonstrating the Effectiveness of Thompson Sampling for Multi-Reaction Combinatorial Chemical Compound Spaces at the Billion-Molecule Scale},
  author  = {Zhadovets, et al.},
  journal = {PLACEHOLDER},
  year    = {2026},
  doi     = {PLACEHOLDER}
}
```
