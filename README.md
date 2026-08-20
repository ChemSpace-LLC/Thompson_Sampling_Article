# Thompson Sampling Article
This repository contains the code and analysis supporting our scientific article "Demonstrating the Effectiveness of Thompson Sampling for Multi-Reaction Combinatorial Chemical Compound Spaces at the Billion-Molecule Scale".

![Abstract](img/png/Abstract_TS.png)

## Abstract

Make-on-demand chemical libraries have expanded to the trillion-scale, pushing traditional virtual screening methods beyond their practical limits. Exhaustive enumeration and docking of such libraries are often computationally prohibitive. This study presents a high-efficiency implementation of Thompson Sampling designed to navigate ultra-large chemical compound spaces, specifically Chemspace Freedom Space 3.0 (9.4 billion molecules) and Enamine REAL Space (version 2025.1, 70.6 billion molecules). By modeling the expected reward of synthons as probabilistic distributions, the algorithm dynamically balances the exploration of diverse chemotypes within the chemical space with the exploitation of high-scoring series. We demonstrate that Thompson Sampling achieves >98% retrieval of top-performing molecules according to the applied scoring functions while screening only 0.1% of the total compound space. In direct benchmarking, Thompson Sampling identified 11.9 times more high-probability hits than a random search over 5 billion compounds. 

Furthermore, our novel parallelized load-balancing strategy achieved an approximately 23.3-fold reduction in screening time, effectively bringing it down from over 1,000 hours to under 50 hours. Differential distribution analysis confirmed the algorithm’s ability to optimize for desired physicochemical properties.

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

> Zhadovets et al. (2025). *Optimization and Benchmarking of Thompson Sampling Algorithm for Exploration of Ultra-Large Chemical Compound Spaces*. doi: [doi.org/PLACEHOLDER](doi.org/PLACEHOLDER)

```bibtex
@article{PLACEHOLDER,
  title   = {Optimization and Benchmarking of Thompson Sampling Algorithm for Exploration of Ultra-Large Chemical Compound Spaces},
  author  = {Zhadovets, et al.},
  journal = {PLACEHOLDER},
  year    = {2025},
  doi     = {PLACEHOLDER}
}
```
