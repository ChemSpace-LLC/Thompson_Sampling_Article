import itertools
from collections import defaultdict
from typing import ClassVar

import numpy as np

# One entry per reaction component: a reagent index, ``Empty`` (-1) for a site
# that is not decided yet, or ``To_Fill`` (None) for the site being selected.
Selection = list[int | None]


class DisallowTracker:
    """
    Tracks which reagent combinations of a single combinatorial reaction have
    already been sampled, so that they are never sampled again (sampling
    without replacement from a virtual combinatorial library).

    A product is identified by a list of reagent indices, one per component
    (reaction site), e.g. [4, 5, 3] = reagent 4 at site 0, 5 at site 1, 3 at site 2.

    Internally the tracker stores, for every *partial* selection, the set of
    reagent indices that must not be chosen for the one open site. A partial
    selection is a tuple in which:
        - an integer >= 0 is a reagent already chosen for that site,
        - ``Empty`` marks a site that is not decided yet (any reagent possible),
        - ``To_Fill`` marks the single site that is currently being chosen.
    Example: key (None, 5, 3) -> {4, 7} means "if site 1 is 5 and site 2 is 3,
    reagents 4 and 7 can no longer be picked for site 0".

    Once all partners of a reagent (or of a pair of reagents) are disallowed,
    the reagent (pair) is exhausted and the information is propagated to the
    keys containing ``Empty`` (see ``_update``).

    Usage: query ``get_disallowed_selection_mask`` while building a selection
    site by site, then register the finished product with ``update``.
    Use ``retire_one_synthon`` to remove a reagent from all of its products.
    """

    # Sentinel: this site has not been decided yet (any reagent is still possible).
    # Used in selection keys and in retire masks.
    Empty: ClassVar[int] = -1
    # Sentinel: this is the one site whose reagent is currently being selected.
    # Exactly one site of a selection key must hold this value.
    To_Fill: ClassVar[None] = None

    def __init__(self, reagent_counts: list[int]) -> None:
        """
        Initialize the tracker for a single reaction.
        :param reagent_counts: number of reagents for each component of the reaction.

        Example: [10, 20, 34] means the reaction has 3 components with
        10, 20, and 34 reagents respectively.
        """

        # number of reagents available at each site
        self._reagent_counts: np.ndarray = np.array(reagent_counts)
        # how many disallowed partners mark a reagent / reagent tuple as exhausted
        # (see _get_reagent_exhaust_counts)
        self._reagent_exhaust_counts: dict[tuple[int, ...], np.int64] = (
            self._get_reagent_exhaust_counts()
        )

        # this is where we keep track of the disallowed combinations:
        # partial selection (tuple with one To_Fill slot) -> set of reagent indices
        # that must not be chosen for the To_Fill slot
        self._disallow_masks: defaultdict[tuple[int | None, ...], set[int]] = (
            defaultdict(set)
        )
        # number of fully specified products registered through the retire routines
        self._n_sampled: int = 0
        # number of products registered through the public update()
        self._n_exhausted: int = 0
        # size of the whole library (product of the reagent counts)
        self._total_product_size: np.int64 = np.prod(self._reagent_counts)

    @property
    def n_components(self) -> int:
        """Returns the number of components in the reaction."""
        return len(self._reagent_counts)

    def _check_dims(self, selection: Selection) -> None:
        """
        Check that a selection has one entry per component of the reaction.
        :raises ValueError: if the length does not match ``n_components``
        """
        if len(selection) != self.n_components:
            raise ValueError(
                f"Selected size {len(selection)} does not match number of components ({self.n_components})"
            )

    def get_disallowed_selection_mask(self, current_selection: Selection) -> set[int]:
        """
        Return the set of disallowed reagents for the current selection.
        :param current_selection: list with one entry per component: a reagent index
            for sites already chosen, ``Empty`` (-1) for sites not decided yet, and
            exactly one ``To_Fill`` (None) for the site being selected.
            Example: [12, None, 5] -> which reagents are disallowed at site 1
            given reagent 12 at site 0 and reagent 5 at site 2.
        :return: set[int] of the indices that are disallowed for the ``To_Fill`` site
        :raises ValueError: if the length is wrong or there is not exactly one ``To_Fill``

        Note: the returned set is the tracker's internal set, not a copy.
        """
        self._check_dims(current_selection)

        if len([v for v in current_selection if v == DisallowTracker.To_Fill]) != 1:
            raise ValueError("Selection must have exactly one 'To_Fill' slot.")

        return self._disallow_masks[tuple(current_selection)]

    def retire_one_synthon(self, component_id: int, synthon_id: int) -> None:
        """
        Retire a single synthon (reagent): every product containing it is marked
        as sampled, so the synthon can never be selected again.
        :param component_id: site (component) the synthon belongs to
        :param synthon_id: index of the synthon (reagent) at that site
        """
        # all other sites are left Empty = "any reagent"
        retire_mask: Selection = [self.Empty] * self.n_components
        retire_mask[component_id] = synthon_id
        self._retire_synthon_mask(retire_mask)

    def _retire_synthon_mask(self, retire_mask: Selection) -> None:
        """
        Internal method to retire synthons.

        Expands a mask that may contain ``Empty`` sites into all products it
        covers that are not yet disallowed, and registers each of them.
        The list ``retire_mask`` is modified in place during the recursion.
        :param retire_mask: one entry per component; a reagent index, or ``Empty``
            for sites that should be expanded over all (still allowed) reagents
        """
        # base case: fully specified product -> register it as sampled
        if retire_mask.count(self.Empty) == 0:
            self._n_sampled += 1
            self._update(retire_mask)
        else:
            # recursive case: expand every Empty site in turn
            for component_id in [
                i for i in range(self.n_components) if retire_mask[i] == self.Empty
            ]:
                retire_mask[component_id] = self.To_Fill
                # 1.0 = reagent still allowed at this site, NaN = already disallowed
                ts_locations = np.ones(shape=self._reagent_counts[component_id])
                disallowed_selections = self.get_disallowed_selection_mask(retire_mask)
                if disallowed_selections:
                    ts_locations[list(disallowed_selections)] = np.nan
                # recurse over every reagent that is still allowed at this site
                for synthon_idx in np.argwhere(~np.isnan(ts_locations)).flatten():
                    # each branch gets its own copy so that sites expanded in
                    # deeper calls do not stay filled in this mask
                    child_mask = list(retire_mask)
                    child_mask[component_id] = synthon_idx
                    self._retire_synthon_mask(child_mask)
                # restore the site to "any reagent" before expanding the next one
                retire_mask[component_id] = self.Empty

    def update(self, selected: Selection) -> None:
        """
        Updates the disallow tracker with the selected reagents.
        :param selected: list[int], one reagent index per component
        :raises ValueError: if the length is wrong or an index is >= the number of
            reagents of its site

        This means that this particular reagent combination will not be sampled again.

        Selected is the list of indexes that maps to what reagent was used at what position
        For example selected = [4, 5, 3]
              means reagent 4 at position 0
                    reagent 5 at position 1
                    reagent 3 at position 2
              will not be sampled again

        Two sentinel values are used in this routine:
            To_Fill = None
            Empty = -1
        """
        self._check_dims(selected)

        for site_id, sel, max_size in zip(
            range(self.n_components), selected, self._reagent_counts
        ):
            if sel is not None and sel >= max_size:
                raise ValueError(
                    f"Invalid reagent index {sel} for site {site_id}, max allowed is {max_size - 1}."
                )

        # all ok so call the internal update
        self._exhaustion_counter()
        self._update(selected)

    def _update(self, selected: Selection) -> None:
        """
        Internal method to update the disallow masks without parameter checks.

        For a selection such as [4, 5, 3] it adds
            4 to the disallowed set of key (None, 5, 3),
            5 to the disallowed set of key (4, None, 3),
            3 to the disallowed set of key (4, 5, None).
        Entries equal to ``Empty`` are skipped. When a set reaches the exhaustion
        count of its key, the method calls itself with the To_Fill slots replaced
        by ``Empty`` to propagate the exhaustion.

        ``selected`` is modified temporarily and restored before returning.
        """
        disallow_mask = self._disallow_masks
        reagent_exhaust_counts = self._reagent_exhaust_counts

        for idx, value in enumerate(selected):
            # save what reagent_index was used at current position and set this
            # index to 'To_Fill' then update the dictionary index by selected (w/None)
            # to include the value - meaning that this value can not be selected if the remaining
            # synthons are selected
            #   [4, 5, 3] -> [None, 5, 3]  then set indexed by disallow_mask[[None,5,3]] gets 'value' added
            #    meaning that 4 can not be selected as a reagent when [None, 5, 3] is selected in the select step
            selected[idx] = self.To_Fill
            # skip open (To_Fill) and undecided (Empty) sites, and values already
            # disallowed; the dict lookup is last so that it is only done for real
            # reagent indices (a defaultdict read would create an empty entry)
            if (
                value is not None  # None == To_Fill
                and value != self.Empty
                and value not in disallow_mask[tuple(selected)]
            ):
                disallow_mask[tuple(selected)].add(value)
                # now we get the counts to see if we need to retire a reagent so
                # get the key, and then get the count for that key
                count_key = tuple(
                    [
                        r_pos
                        for r_pos, r_idx in enumerate(selected)
                        if r_idx != self.To_Fill
                    ]
                )
                # exhausted when the number of disallowed reagents equals the
                # number of products that contain the fixed reagents of the key
                if reagent_exhaust_counts[count_key] == len(
                    disallow_mask[tuple(selected)]
                ):
                    # Here comes the confusing part.
                    # If we have exhausted a reagent then we need to update the disallow for 'Empty' pairs.
                    # Let say we are updating [None, 5, 3] and have exhausted pair 5,3 then we need to
                    # say that if we get the pattern [-1, 5, None] during the select step
                    # meaning that we spot 0 is Empty, 1 has reagent_id = 5 and 2 is currently being selected
                    # that we do not select a 3 for position 2 or a 5 for position 1.
                    # The following recursive call deals with that.

                    self._update(
                        [self.Empty if v == self.To_Fill else v for v in selected]
                    )
            selected[idx] = value

    def _get_reagent_exhaust_counts(self) -> dict[tuple[int, ...], np.int64]:
        """
        Returns a dictionary denoting when reagents for a site are exhausted.

        For example is the reagent counts are [3,4,5] then the dictionary looks like this:
            {(0,): 20, (1,): 15, (2,): 12, (0, 1): 5, (0, 2): 4, (1, 2): 3}
        which means that a *particular* reagent at:
            site 0 is exhausted if it has been sampled in 20 (4*5) molecules,
            site 1 is exhausted if it has been sampled in 15 (3*5) molecules,
            ...
        also:
            A *particular pair* of reagents used in sites (0,2) are exhausted if they have been sampled 4 times
            and so on for the other reagents sites

        :return: dict[tuple[int,], int] mapping a tuple of site positions to the number
            of products that contain one particular reagent (tuple) at those sites;
            the tuple of all sites is excluded (that is a single product).
        """
        s = range(self.n_components)
        all_set = {*s}
        power_set = itertools.chain.from_iterable(
            itertools.combinations(s, r) for r in range(1, self.n_components)
        )
        return {
            p: np.prod(self._reagent_counts[list(all_set - {*p})]) for p in power_set
        }

    def reaction_exhausted(self) -> bool:
        """
        Return True once the number of products registered through ``update``
        reaches the size of the whole library, i.e. nothing is left to sample.
        """
        return bool(self._n_exhausted >= self._total_product_size)

    def _exhaustion_counter(self) -> None:
        """Count one more product registered through the public ``update``."""
        self._n_exhausted += 1
