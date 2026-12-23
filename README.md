# Thompson Sampling

This repository contains the code and analysis supporting our scientific article "Demonstrating the Effectiveness of Thompson Sampling for Multi-Reaction Combinatorial Chemical Compound Spaces at the Billion-Molecule Scale".

![Abstract](img/png/title.png)


## Abstract

Make-on-demand chemical libraries now span trillions of synthetically accessible molecules, rendering exhaustive virtual screening computationally intractable. Thompson Sampling offers a principled probabilistic alternative, yet its effectiveness in multi-reaction combinatorial spaces at the billion-molecule scale has not been systematically established. Herein, we deploy Thompson Sampling on Chemspace Freedom Space 3.0 (9.4 billion molecules) and Enamine REAL Space (version 2025.1, 70.6 billion molecules), and introduce a parallel load-balancing strategy that mitigates the workload heterogeneity inherent in multi-reaction synthon-based spaces, thereby reducing the simulated makespan by up to 24-fold at 200 cores. 

Across regression and classification scoring functions, the algorithm consistently recovers more than 98% of top-scoring molecules by evaluating only 0.1% of the compound space. In a virtual screening simulation using the Enamine REAL Space, Thompson Sampling identified 11.9 times more high-probability hits than random enumeration of 5 billion compounds, and under an equal evaluation budget of 70.6 million molecules, it achieved an 843-fold higher virtual hit rate. Distributional analysis further demonstrates that the Search stage actively enriches the sampled population toward desired physicochemical properties, as shown by cLogP and molecular weight. These results establish Thompson Sampling as a practical, model-agnostic framework for next-generation virtual screening pipelines operating at the billion-molecule scale.

**The manuscript is currently under revision. The doi will be available once it is published.**

## Files navigation 🧭

```
.
├── src/
│   ├── ts_parallel_run.py     # Parallel Thompson Sampling via CLI (main)
│   ├── ts_main.py             # Thompson Sampling via CLI (main)
│   ├── disallow_tracker.py    # DisallowTracker: tracks sampled products
│   ├── evaluators.py          # Evaluation function classes
│   ├── reagent.py             # Reagent class: builds/updates the prior
│   ├── config.py              # Config: reads and checks the toml config of a run
│   ├── ts_utils.py            # Secondary functions to keep the main code smooth
│   ├── thompson_sampling.py   # ThompsonSampling class: runs the sampling
│   ├── ts_logger.py           # Logger class
│   └── datasets.py            # Environment setup support (chemprop helper)
├── notebook/
│   ├── space_processing.ipynb # Data preprocessing
│   └── graph_builder.ipynb    # Figures of the article
├── models/
│   ├── HIV/HIV_model.pt       # Pretrained HIV model
│   └── PIK3CA/PIK3CA_model.pt # Pretrained PIK3CA model
├── img/
│   ├── png/                   # Article figures (png)
│   └── eps/                   # Article figures (eps)
├── data/                      # Results of experiments 1-6
├── environment.yml            # Conda environment (ts_env)
├── .env.example               # Template of environment variables
└── LICENSE
```

## Environment

A [conda](https://docs.conda.io/) environment with all required dependencies is provided. Python 3.12 is recommended.

- Create and activate the conda environment included in this repo:

```bash
conda env create -f ts_env.yml
conda activate ts_env
```

- vital dirs:

```bash
mkdir -p data/raw_synthons/
```

- If you use `chemprop` from the same conda env, copy the bundled helper `datasets.py` into the package data (example path may vary by installation):

```bash
cp src/datasets.py ~/anaconda3/envs/ts_env/lib/python3.12/site-packages/chemprop/data
```

or

```bash
cp src/datasets.py ~/miniconda3/envs/ts_env/lib/python3.12/site-packages/chemprop/data
```

- Before each run (in every new shell session), limit the number of threads per process. `ts_parallel_run.py` pins every job to a single core, and without these limits numpy, PyTorch and Chemprop each start one thread per core of the machine, which oversubscribes the pinned core and slows the job down:

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
```

## How to run Thompson Sampling 🔍

- Place your space data (for example, `synthons.txt` and `reactions.txt`) under `data/raw_synthons/<space_name>`.
- Use `space_processing.ipynb` to split and preprocess the raw files, creating per-reagent `.smi` files and an `order.txt` for batch runs.

### Run a single reaction

- Run a single reaction using the main CLI `src/ts_main.py` (replace `<project_name>` and `<reaction_id>`):

```bash
python src/ts_main.py --config projects/<project_name>/config/project_config.toml --reaction_id <reaction_id>
```
- Use the `-v/--verbose` flag to print progress bars and logs to the terminal.

### Run many reactions in parallel

- Use `src/ts_parallel_run.py` to process multiple reactions listed in an `order.txt` file:

```bash
python src/ts_parallel_run.py --num_processes 7 --order data/processed_synthons/<space_name>/order.txt --config projects/<project_name>/config/project_config.toml
```
- Use the `-v/--verbose` flag to print progress bars and logs to the terminal.


### Run in background with `nohup`:

```bash
nohup python src/ts_main.py --config projects/<project_name>/config/project_config.toml --reaction_id <reaction_id> &
```

```bash
nohup python src/ts_parallel_run.py --num_processes 7 --order data/processed_synthons/<space_name>/order.txt --config projects/<project_name>/config/project_config.toml &
```

## Citation

If you use this code or data in your research, please cite our paper:

> Zhadovets et al. Demonstrating the Effectiveness of Thompson Sampling for Multi-Reaction Combinatorial Chemical Compound Spaces at the Billion-Molecule Scale. Manuscript under revision, 2027.

```bibtex
@unpublished{zhadovets_thompson_sampling,
  title  = {Demonstrating the Effectiveness of {Thompson} Sampling for Multi-Reaction Combinatorial Chemical Compound Spaces at the Billion-Molecule Scale},
  author = {Zhadovets, Oleksandr and others},
  note   = {Manuscript under revision},
  year   = {2027}
}
```

## Acknowledgments

This repo is based on the code by:
>Klarich et al. (2024) *Thompson Sampling─An Efficient Method for Searching Ultralarge Synthesis on Demand Databases*. doi: [doi.org/10.1021/acs.jcim.3c01790](https://doi.org/10.1021/acs.jcim.3c01790), GitHub: [github.com/PatWalters/TS/tree/main](https://github.com/PatWalters/TS/tree/main).

## License
The code in this repository is released under the MIT License (see [LICENSE](LICENSE)).
The license covers the code only. Chemspace Freedom Space and Enamine REAL Space data are not covered and are subject to their providers' terms. The spaces can be obtained directly from the corresponding companies to reproduce the experiments.

## Tips 💡

> In case of emergency, run the following command in a separate terminal window:
>```bash
>pkill -f "python"   # kills ALL of your Python processes
>```
> If that doesn't work:
>```bash
>pkill -u "your.username"   # kills ALL of your processes and ends your sessions
>```

> Run the scripts from the same level as the `src/` and `projects/` folders to avoid unpredictable behaviour.

> Allocate no more than one `num_processes` per 2 GB of free RAM — even for lightweight evaluation — to avoid running out of memory.

> It's always a good idea to check that `projects/<project_name>/logs/general/critical.log` and `projects/<project_name>/logs/general/error.log` are empty when the run finishes.

> Make sure you have at least 10 GB of free disk space before running the script.

> It's strongly recommended not to run the algorithm on a mounted disk.

> If ML-/DL-based evaluation functions return no predictions, it's almost certainly a version mismatch between the packages used to train the model and those used to run inference.
