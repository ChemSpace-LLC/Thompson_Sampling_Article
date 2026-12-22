import math
import random
from collections.abc import Callable
from typing import cast

import numpy as np
import ts_utils
from config import Mode
from disallow_tracker import DisallowTracker, Selection
from evaluators import Evaluator
from loguru import logger
from rdkit import Chem
from rdkit.Chem import AllChem, rdChemReactions
from reagent import Reagent

# One entry of the search results: [score, SMILES, product name].
SearchResult = list[list[float | str]]

# Finite warmup results: one (score, SMILES, product name) tuple per evaluated product.
WarmupResult = list[tuple[float, str, str]]


class ThompsonSampler:
    """
    Thompson sampling search over the products of one combinatorial reaction.

    Typical usage (see ts_main.py):
        ts = ThompsonSampler(mode)
        ts.read_reagents(files); ts.set_reactions(...); ts.set_evaluator(...)
        ts.warmup(num_warmup_trials)    # score random products, set the reagent priors
        ts.search(num_iterations)       # pick reagents by sampling from their posteriors

    Reagents are identified by their index within a component. A
    ``DisallowTracker`` guarantees that no product is evaluated twice.
    """

    def __init__(self, mode: Mode) -> None:
        """
        Basic init
        :param mode: maximize or minimize
        """
        # Annotation only, the values are set in read_reagents.
        # The reaction consists of components that are lists of reagents:
        # [component_1, ..., component_n], where component_1 == [reagent_1, ..., reagent_m]
        self.components: list[list[Reagent]]
        self.reaction_id: str
        # prefix of the product names: the reaction id without the "sub..." suffix
        self._name_prefix: str
        self.reactions: dict[str, rdChemReactions.ChemicalReaction] = {}
        self.num_prods: int = 0
        self.logging_frequency: int = 0
        # True once there is nothing left to sample (the search then stops)
        self._exhausted: bool = False
        # None until set_evaluator is called
        self.evaluator: Evaluator = None  # type: ignore[assignment]
        # None until read_reagents is called
        self._disallow_tracker: DisallowTracker = None  # type: ignore[assignment]
        # index of the reagent to select from an array of sampled scores (NaN = disallowed)
        self.pick_function: Callable[[np.ndarray], np.intp]
        # returns the best [score, smiles, name] entry of the search results
        self._top_func: Callable[[SearchResult], list[float | str]]
        match mode:
            case "maximize":
                self.pick_function = np.nanargmax
                self._top_func = max
            case "minimize":
                self.pick_function = np.nanargmin
                self._top_func = min
            case _:
                raise ValueError(f"{mode} is not a supported mode.")

    def read_reagents(self, reagent_file_list: list[str]) -> None:
        """
        Reads the reagents from reagent_file_list, counts the possible products and
        creates the disallow tracker (exactly one reaction is supported per run).
        :param reagent_file_list: List of reagent filepaths
        :raises ValueError: if the files belong to more than one reaction
        """
        self.reaction_id, self.components = ts_utils.read_reagents(reagent_file_list)
        self._name_prefix = self.reaction_id.split("sub")[0]

        components_lengths = [len(component) for component in self.components]
        self.num_prods = math.prod(components_lengths)

        logger.info(f"{self.num_prods:,d} possible products.")
        self._disallow_tracker = DisallowTracker(components_lengths)

    def get_num_prods(self) -> int:
        """
        Get the total number of possible products
        :return: num_prods
        """
        return self.num_prods

    def set_evaluator(self, evaluator: Evaluator) -> None:
        """
        Define the evaluator
        :param evaluator: evaluator instance, must subclass evaluators.Evaluator (it then
            defines evaluate, evaluate_warmup and takes_smiles)
        :raises TypeError: if the evaluator does not subclass Evaluator
        """
        if not isinstance(evaluator, Evaluator):
            raise TypeError(
                f"Inappropriate evaluator class {type(evaluator).__name__}: "
                "it must subclass evaluators.Evaluator."
            )
        self.evaluator = evaluator

    def set_reactions(self, reactions_smarts: dict[str, str]) -> None:
        """Define the reactions
        :param reactions_smarts: reaction SMARTS strings, keyed by reaction id
        """
        for reaction_id, reaction_smarts in reactions_smarts.items():
            self.reactions[reaction_id] = AllChem.ReactionFromSmarts(reaction_smarts)

    def set_logging_frequency(self, logging_frequency: int) -> None:
        """Define how frequently log stats at the search stage
        :param logging_frequency: log stats every N iteration
        """
        self.logging_frequency = logging_frequency

    def _run_reaction(
        self, reagents_list: list[int]
    ) -> tuple[list[Reagent], tuple, str]:
        """Run the reaction for one set of reagents
        :param reagents_list: reagent index for each component of the reaction
        :return: the selected reagents, the output of RDKit's RunReactants (empty if
            the reaction gave no product) and the name of the product
        """
        selected_reagents = [
            self.components[component_id][reagent_id]
            for component_id, reagent_id in enumerate(reagents_list)
        ]
        product = self.reactions[self.reaction_id].RunReactants(
            [reagent.mol for reagent in selected_reagents]
        )
        product_name = "_".join(
            [self._name_prefix] + [reagent.name for reagent in selected_reagents]
        )
        return selected_reagents, product, product_name

    def evaluate(self, reagents_list: list[int]) -> tuple[str, str, float]:
        """Run the reaction for one set of reagents and score the product
        :param reagents_list: reagent index for each component of the reaction
        :return: SMILES of the product, name of the product and its score
            (the score is NaN and the SMILES "FAIL" if the reaction gave no product)
        """
        selected_reagents, product, product_name = self._run_reaction(reagents_list)
        score, product_smiles = np.nan, "FAIL"
        if product:
            product_mol = product[0][0]  # RunReactants returns Tuple[Tuple[Mol]]
            try:
                Chem.SanitizeMol(product_mol)
            except ValueError:
                logger.warning(
                    f"Molecule {product_name} can not be sanitized. Selected reagents: {[Chem.MolToSmiles(i.mol) for i in selected_reagents]}."
                )
            product_smiles = Chem.MolToSmiles(product_mol)

            # Determine the scoring units based on the evaluator class
            if self.evaluator.takes_smiles:
                score = self.evaluator.evaluate(product_smiles)
            else:
                score = self.evaluator.evaluate(product_mol)

            if np.isfinite(score):
                [reagent.add_score(score) for reagent in selected_reagents]
            else:
                logger.warning(
                    f"{product_name}, {product_smiles} is not finite - {score=}."
                )
        return product_smiles, product_name, score

    def evaluate_warmup(
        self, products: list[list[int]]
    ) -> tuple[WarmupResult, np.ndarray]:
        """Run the reactions for many products at once, score them and give the
        scores to the reagents they were made from
        :param products: reagent index for each component, for every product
        :return: the finite results as (score, SMILES, name) and the array of all scores
            (NaN for failed evaluations); products without a reaction product are skipped
        """
        product_name_list = []
        product_smiles_list = []
        # RDKit molecules are only kept for evaluators that need them
        product_mol_list: list | None = None if self.evaluator.takes_smiles else []

        selected_reagents_list = []

        # Run the reaction of every product
        for reagents_list in ts_utils.progress_bar(
            products, desc="Preparing reagents for evaluation"
        ):
            selected_reagents, product, product_name = self._run_reaction(
                reagents_list
            )
            if not product:
                # Keep name / reagents / smiles / mol lists aligned with the score
                # array: failed reactions are skipped entirely.
                logger.warning(f"{product_name}: reaction returned no product.")
                continue
            product_name_list.append(product_name)
            selected_reagents_list.append(selected_reagents)
            product_mol = product[0][0]  # RunReactants returns Tuple[Tuple[Mol]]
            try:
                Chem.SanitizeMol(product_mol)
            except ValueError:
                logger.warning(
                    f"Molecule {product_name} can not be sanitized. Selected reagents: {[Chem.MolToSmiles(i.mol) for i in selected_reagents]}."
                )
            product_smiles = Chem.MolToSmiles(product_mol)
            product_smiles_list.append(product_smiles)
            if product_mol_list is not None:
                product_mol_list.append(product_mol)

        product_name_list = np.array(product_name_list)
        product_smiles_list = np.array(product_smiles_list)

        # Determine the scoring units based on the evaluator class
        if self.evaluator.takes_smiles:
            score_array = self.evaluator.evaluate_warmup(product_smiles_list)
        else:
            product_mol_array = np.array(product_mol_list, dtype="object")
            score_array = self.evaluator.evaluate_warmup(product_mol_array)

        # Give the scores to the reagents and collect the finite results
        warmup_results: WarmupResult = []
        if score_array is None or not np.isfinite(score_array).any():
            raise RuntimeError("Score array is empty or contains no finite scores!")
        else:
            score_array_size = score_array.size

        for i in ts_utils.progress_bar(
            range(score_array_size),
            desc="Assigning scores to reagents",
        ):
            score = float(score_array[i])
            product_smiles = product_smiles_list[i]
            product_name = product_name_list[i]

            if np.isfinite(score):
                [reagent.add_score(score) for reagent in selected_reagents_list[i]]
                warmup_results.append((score, product_smiles, product_name))
            else:
                logger.warning(
                    f"{product_name}, {product_smiles} is not finite - {score=}."
                )
        return warmup_results, score_array

    def warmup(self, num_warmup_trials: int) -> WarmupResult:
        """Warmup phase, each reagent is sampled num_warmup_trials times with random partners
        :param num_warmup_trials: number of times to sample each reagent
        """
        warmup_products_to_eval: list[list[int]] = []
        n_components = len(self.components)
        for component_id, component in enumerate(self.components):
            # the other components of the reaction
            partner_ids = [i for i in range(n_components) if i != component_id]

            for reagent_id in ts_utils.progress_bar(
                range(len(component)),
                desc=f"Warmup {component_id + 1} / {n_components}",
            ):
                for _ in range(num_warmup_trials):
                    current_list: Selection = [DisallowTracker.Empty] * n_components
                    current_list[component_id] = DisallowTracker.To_Fill
                    disallow_mask = self._disallow_tracker.get_disallowed_selection_mask(
                        current_list
                    )
                    if reagent_id not in disallow_mask:
                        # this reagent is still allowed: select it
                        current_list[component_id] = reagent_id
                        # Randomly select reagents for each additional component of the reaction
                        for partner_id in partner_ids:
                            # tell the disallow tracker which site we are filling
                            current_list[partner_id] = DisallowTracker.To_Fill
                            # get the new disallow mask
                            disallow_mask = self._disallow_tracker.get_disallowed_selection_mask(
                                current_list
                            )
                            selection_score_array = np.random.uniform(
                                size=len(self.components[partner_id])
                            )
                            # null out the disallowed ones
                            selection_score_array[list(disallow_mask)] = np.nan
                            # and select a random one
                            current_list[partner_id] = np.nanargmax(
                                selection_score_array
                            ).item(0)
                        self._disallow_tracker.update(current_list)
                        if self._disallow_tracker.reaction_exhausted():
                            self._exhausted = True
                        warmup_products_to_eval.append(cast(list[int], current_list))

        warmup_results, score_array = self.evaluate_warmup(warmup_products_to_eval)

        # failed evaluations are NaN; statistics must use finite scores only
        finite_scores = score_array[np.isfinite(score_array)]
        logger.info(
            f"{score_array.size:,d} evals ({finite_scores.size:,d} finite) | "
            f"{(score_array.size / self.get_num_prods()) * 100:0.3f}% of total | "
            f"mean ± std: {np.mean(finite_scores):0.4f} ± {np.std(finite_scores):0.4f} | "
            f"min/max score: {np.min(finite_scores):0.4f}/{np.max(finite_scores):0.4f}."
        )
        # initialize each reagent
        prior_mean = np.mean(finite_scores)
        prior_std = np.std(finite_scores)
        if not prior_std > 0:  # 0 or NaN
            logger.warning("Warmup scores have zero variance; using prior_std=1e-6.")
            prior_std = 1e-6
        for component_id, component in enumerate(self.components):
            for reagent_id, reagent in enumerate(component):
                try:
                    reagent.init_given_prior(prior_mean=prior_mean, prior_std=prior_std)
                except ValueError:
                    logger.warning(
                        f"Skipping reagent {reagent.name} because there were no successful evaluations during warmup."
                    )
                    self._disallow_tracker.retire_one_synthon(component_id, reagent_id)
        return warmup_results

    def search(self, num_iterations: int) -> SearchResult:
        """Run the search
        :param num_iterations: number of search iterations
        :return: the finite results, one [score, SMILES, name] entry per evaluated product
        """
        search_result: SearchResult = []
        random_numbers_generator = np.random.default_rng()
        for iteration in ts_utils.progress_bar(range(num_iterations), desc="Search"):
            if self._exhausted:
                logger.warning(
                    f"No synthons left for reaction {self.reaction_id}. Stopping search."
                )
                break

            n_components = self._disallow_tracker.n_components
            components_shuffled = random.sample(range(n_components), n_components)
            selected_reagents: Selection = [DisallowTracker.Empty] * n_components
            pick_failed = False
            for component_id in components_shuffled:
                reagent_list = self.components[component_id]
                selected_reagents[component_id] = DisallowTracker.To_Fill
                disallow_mask = self._disallow_tracker.get_disallowed_selection_mask(
                    selected_reagents
                )
                stds = np.array([r.current_std for r in reagent_list])
                means = np.array([r.current_mean for r in reagent_list])
                sampled_scores = (
                    random_numbers_generator.normal(size=len(reagent_list)) * stds
                    + means
                )
                if disallow_mask:
                    sampled_scores[np.array(list(disallow_mask))] = np.nan
                try:
                    selected_reagents[component_id] = self.pick_function(sampled_scores)
                except ValueError:
                    logger.warning(
                        f"No selectable reagents left for {self.reaction_id} "
                        f"(component {component_id}). Stopping the search."
                    )
                    self._exhausted = True
                    pick_failed = True
                    break
            if pick_failed:
                continue
            self._disallow_tracker.update(selected_reagents)
            if self._disallow_tracker.reaction_exhausted():
                self._exhausted = True

            # Run the reaction and score the product
            smiles, name, score = self.evaluate(
                reagents_list=cast(list[int], selected_reagents)
            )
            if np.isfinite(score):
                search_result.append([score, smiles, name])
            else:
                logger.warning(f"{name}, {smiles} is not finite - {score=}.")
            if (
                self.logging_frequency > 0
                and search_result
                and iteration % self.logging_frequency == 0
            ):
                top_score, top_smiles, top_name = self._top_func(search_result)
                logger.info(
                    f"Iteration {iteration} | Top Score: {top_score:0.4f} | Name: {top_name} | SMILES: {top_smiles}."
                )
        return search_result
