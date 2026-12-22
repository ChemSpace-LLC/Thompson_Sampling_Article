from typing import Literal, cast

import numpy as np
from rdkit import Chem

# "warmup": scores are only collected; "search": scores update the posterior.
Phase = Literal["warmup", "search"]


class Reagent:
    """
    A single reagent (synthon) of a reaction component, together with the
    Bayesian estimate of the score distribution of the products it takes part in.

    The score of a reagent is modelled as a normal distribution whose mean is
    unknown and whose variance (``known_var``) is assumed known. The estimate of
    the mean is kept as a normal posterior (``current_mean``, ``current_std``).

    Life cycle:
        1. ``warmup`` phase: ``add_score`` only stores the observed scores.
        2. ``init_given_prior`` sets the prior, switches to the ``search`` phase and
           replays the stored scores as Bayesian updates.
        3. ``search`` phase: every ``add_score`` performs a Bayesian update.

    ``current_mean`` and ``current_std`` are what the Thompson sampling step uses
    to draw a sample for this reagent.
    """

    __slots__ = [
        "current_mean",
        "current_phase",
        "current_std",
        "initial_scores",
        "known_var",
        "mol",
        "name",
        "reaction_id",
        "smiles",
    ]

    def __init__(
        self,
        name: str,
        smiles: str,
        reaction_id: str,
    ) -> None:
        """
        Basic init
        :param name: Reagent name
        :param smiles: smiles string
        :param reaction_id: ID of the reaction the reagent belongs to (taken from the
            synthon file name, e.g. "228777")

        :raises ValueError: if RDKit cannot parse ``smiles``
        """
        self.smiles: str = smiles
        self.name: str = name
        mol = Chem.MolFromSmiles(self.smiles)
        if mol is None:
            raise ValueError(
                f"RDKit could not parse the SMILES of reagent {name} "
                f"(reaction {reaction_id}): {smiles}"
            )
        self.mol: Chem.Mol = mol
        self.reaction_id: str = reaction_id
        # scores collected during warmup (replayed by init_given_prior)
        self.initial_scores: list[float] = []
        # assumed variance of the observed scores; set in init_given_prior
        self.known_var: float | None = None
        self.current_phase: Phase = "warmup"
        # mean and standard deviation of the current posterior of the reagent
        self.current_mean: float = 0
        self.current_std: float = 0

    def add_score(self, score: float) -> None:
        """
        Either adds a score to self.initial_scores if self.current_phase == "warmup", otherwise, does the bayesian
        update of the mean and standard deviation.
        :param score: New score collected for the reagent
        :return: None
        :raises RuntimeError: if ``current_phase`` is neither "warmup" nor "search"
        """
        match self.current_phase:
            case "search":
                current_var = self.current_std**2
                # Then do the bayesian update
                self.current_mean = self._update_mean(
                    current_var=current_var, observed_value=score
                )
                self.current_std = self._update_std(current_var=current_var)
            case "warmup":
                self.initial_scores.append(score)
            case _:
                raise RuntimeError(
                    f"self.current_phase should be warmup or search, found {self.current_phase}"
                )

    def init_given_prior(self, prior_mean: float, prior_std: float) -> None:
        """
        After warmup, set the prior distribution from the given parameters and replay the warmup scores.

        The meaning of "prior" here is the distribution before any scores have been seen for this reagent.
        This would typically be the from the score distribution seen across all reagents during the warm up phase.
        The specific values seen during warmup (stored in initial_scores) will then be run as updates just
        as they would be during the regular search phase.

        :param prior_mean: Mean of the prior distribution
        :param prior_std: Standard deviation of the prior distribution
        :raises ValueError: if no warmup scores have been collected yet
            (the caller relies on this to skip reagents without successful evaluations)
        :raises RuntimeError: if the reagent has already been initialized

        Note: ``prior_std`` also sets the assumed variance of the observed scores
        (``known_var = prior_std**2``); it must be non-zero for the updates to be defined
        (the caller replaces a zero warmup std by a small positive value).
        """
        if self.current_phase != "warmup":
            raise RuntimeError(f"Reagent {self.name} has already been initialized.")
        elif not self.initial_scores:
            raise ValueError(
                f"Must collect initial scores before initializing Reagent {self.name}"
            )

        self.current_std = prior_std
        self.current_mean = prior_mean
        # Assumption: the standard deviation of the scores of a reagent is taken to be the
        # standard deviation of all warmup scores. The true value is probably smaller, but
        # this works well in practice.
        self.known_var = prior_std**2

        self.current_phase = "search"
        for score in self.initial_scores:
            self.add_score(score)

    def _update_mean(self, current_var: float, observed_value: float) -> float:
        """
        Bayesian update to the mean (normal prior, normal likelihood with known variance):
            mean' = (current_var * observed_value + known_var * mean) / (current_var + known_var)
        Only valid in the search phase, when ``known_var`` is set.
        :param current_var: The current variance
        :param observed_value: value to use to update the mean
        :return: the updated mean
        """
        known_var = cast(
            float, self.known_var
        )  # set in init_given_prior; no-op at runtime
        numerator = current_var * observed_value + known_var * self.current_mean
        denominator = current_var + known_var
        return numerator / denominator

    def _update_std(self, current_var: float) -> float:
        """
        Bayesian update to the standard deviation:
            var' = current_var * known_var / (current_var + known_var)
        Only valid in the search phase, when ``known_var`` is set.
        :param current_var: The current variance
        :return: the updated standard deviation
        """
        known_var = cast(
            float, self.known_var
        )  # set in init_given_prior; no-op at runtime
        numerator = current_var * known_var
        denominator = current_var + known_var
        return np.sqrt(numerator / denominator)
