"""
The config of a Thompson sampling run: reading, validating and resolving the toml file.

Example of a config file (the sections of the file are the sections of ``Config``)::

    [input]
    project_name = "project_name"
    synthons_path = "data/processed_synthons/Freedom_3_0_200_k_11_18/"
    # num_warmup_trials = 10       # optional: 3 for two components, otherwise 10

    [parameters]
    ts_mode = "maximize"           # or "minimize"
    percentage_to_iterate = 0.1    # % of all products, or: num_ts_iterations = 1000
    logging_frequency = 1000000    # iterations, or: log_every_percent = 1

    [evaluator]
    class_name = "LogPEvaluator"   # a class of evaluators.py

    [evaluator.argument]           # passed to the evaluator; may be empty
    pass = "pass"

    [output]
    logs_path = "projects/project_name/logs"
    results_path = "projects/project_name/results"

A ``Config`` only reads and checks the file, and lists the files of the synthons. It has
no side effects: the evaluator is created by ``Config.evaluator.create()`` and the output
folders by ``Config.output.create_directories()``. Everything in it is read-only.
"""

import importlib
import os
import tomllib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, get_args

import pandas as pd

if (
    TYPE_CHECKING
):  # evaluators imports torch and chemprop: it is only imported when needed
    from evaluators import Evaluator

# "maximize": pick the reagent with the highest sampled score; "minimize": the lowest.
Mode = Literal["maximize", "minimize"]


def default_num_warmup_trials(n_components: int) -> int:
    """Warmup trials per reagent when the config does not set them: 3 for a reaction
    with two components, 10 otherwise"""
    return 3 if n_components == 2 else 10


def _read_toml(toml_path: str) -> dict[str, Any]:
    # tomllib reads bytes: a toml file is UTF-8 by definition
    with open(toml_path, "rb") as f:
        try:
            return tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise ValueError(f"{toml_path}: not valid toml: {e}") from e


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    section = raw.get(name)
    if not isinstance(section, dict):
        # a ValueError on purpose: Config adds the file name to every ValueError
        raise ValueError(f"the section [{name}] is missing")  # noqa: TRY004
    return section


def _check_keys(
    section: dict[str, Any], name: str, required: set[str], optional: set[str]
) -> None:
    """Fail on missing and unknown keys: a misspelled optional key would otherwise be
    ignored without a word"""
    missing = required - section.keys()
    unknown = section.keys() - required - optional
    if missing:
        raise ValueError(f"[{name}] is missing the keys {sorted(missing)}")
    if unknown:
        raise ValueError(
            f"[{name}] has unknown keys {sorted(unknown)}, allowed: {sorted(required | optional)}"
        )


def reaction_id_of_file(component_filename: str) -> str:
    """The reaction ID in the name of a synthon file

    The files are named ``synthon_<reaction id>_<component number>.smi``, for example
    data/processed_synthons/synthon_228777_1.smi -> 228777. The ID can contain underscores
    (synthon_m_68cbbsub1_1.smi -> m_68cbbsub1): the component number is what follows the
    last one. This is the only rule that tells which reaction a file belongs to.
    """
    return (
        os.path.basename(component_filename)
        .removeprefix("synthon_")
        .removesuffix(".smi")
        .rsplit("_", 1)[0]
    )


def _read_reaction(synthons_path: str, reaction_id: str) -> tuple[tuple[str, ...], str]:
    """The synthon files (one per component, in order) and the SMARTS of a reaction"""
    # exactly the files of this reaction: "_a_" is in synthon_x_a_1.smi, a file of x_a
    reagent_files = sorted(
        os.path.join(synthons_path, f)
        for f in os.listdir(synthons_path)
        if f.endswith(".smi") and reaction_id_of_file(f) == reaction_id
    )
    if not reagent_files:
        raise ValueError(
            f"no synthon files of reaction {reaction_id} in {synthons_path}"
        )

    subreactions_path = os.path.join(synthons_path, "subreactions_df.csv")
    # the ids are read as text: a column of only numeric ids would become integers
    subreactions = pd.read_csv(subreactions_path, dtype={"reaction_id": str})
    reaction_rows = subreactions[subreactions["reaction_id"] == reaction_id]
    if reaction_rows.empty:
        raise ValueError(f"reaction {reaction_id} is not in {subreactions_path}")
    return tuple(reagent_files), reaction_rows["Reaction"].iloc[0]


@dataclass(frozen=True, slots=True)
class InputConfig:
    """The [input] section, with the synthon files and the SMARTS of the reaction"""

    project_name: str
    reaction_id: str
    synthons_path: str
    reagent_files: tuple[str, ...]  # one file per component of the reaction
    reaction_smarts: str
    num_warmup_trials: int

    @classmethod
    def from_toml(cls, section: dict[str, Any], reaction_id: str) -> "InputConfig":
        _check_keys(
            section,
            "input",
            required={"project_name", "synthons_path"},
            optional={"num_warmup_trials"},
        )
        reagent_files, reaction_smarts = _read_reaction(
            section["synthons_path"], reaction_id
        )
        num_warmup_trials = section.get("num_warmup_trials")
        if num_warmup_trials is None:
            num_warmup_trials = default_num_warmup_trials(len(reagent_files))
        return cls(
            project_name=section["project_name"],
            reaction_id=reaction_id,
            synthons_path=section["synthons_path"],
            reagent_files=reagent_files,
            reaction_smarts=reaction_smarts,
            num_warmup_trials=num_warmup_trials,
        )

    @property
    def reactions_smarts(self) -> dict[str, str]:
        """The SMARTS by reaction id, as ``ThompsonSampler.set_reactions`` expects them"""
        return {self.reaction_id: self.reaction_smarts}


@dataclass(frozen=True, slots=True)
class ParametersConfig:
    """The [parameters] section"""

    ts_mode: Mode
    # the number of search iterations is either given, or a percentage of all products
    num_ts_iterations: int | None = None
    percentage_to_iterate: float | None = None
    # how often to log: either given, or a percentage of the iterations
    logging_frequency: int | None = None
    log_every_percent: float | None = None

    def __post_init__(self) -> None:
        if self.ts_mode not in get_args(Mode):
            raise ValueError(
                f"[parameters] ts_mode must be one of {get_args(Mode)}, got {self.ts_mode!r}"
            )
        if self.num_ts_iterations is None and self.percentage_to_iterate is None:
            raise ValueError(
                "[parameters] needs num_ts_iterations or percentage_to_iterate"
            )
        if self.logging_frequency is None and self.log_every_percent is None:
            raise ValueError(
                "[parameters] needs logging_frequency or log_every_percent"
            )

    @classmethod
    def from_toml(cls, section: dict[str, Any]) -> "ParametersConfig":
        _check_keys(
            section,
            "parameters",
            required={"ts_mode"},
            optional={
                "num_ts_iterations",
                "percentage_to_iterate",
                "logging_frequency",
                "log_every_percent",
            },
        )
        return cls(**section)

    @property
    def minimize(self) -> bool:
        return self.ts_mode == "minimize"

    def resolve_num_ts_iterations(self, num_prods: int) -> int:
        """The number of search iterations, for a library of ``num_prods`` products"""
        if self.num_ts_iterations is not None:
            return self.num_ts_iterations
        assert self.percentage_to_iterate is not None  # checked in __post_init__
        return round((num_prods * self.percentage_to_iterate) / 100)

    def resolve_logging_frequency(self, num_ts_iterations: int) -> int:
        """Log every this many iterations, for a search of ``num_ts_iterations``"""
        if self.logging_frequency is not None:
            return self.logging_frequency
        assert self.log_every_percent is not None  # checked in __post_init__
        return round((num_ts_iterations * self.log_every_percent) / 100)


@dataclass(frozen=True, slots=True)
class EvaluatorConfig:
    """The [evaluator] section"""

    class_name: str  # a class of evaluators.py
    argument: dict[str, Any] = field(default_factory=dict)  # given to the class

    @classmethod
    def from_toml(cls, section: dict[str, Any]) -> "EvaluatorConfig":
        _check_keys(
            section, "evaluator", required={"class_name"}, optional={"argument"}
        )
        return cls(**section)

    def create(self) -> "Evaluator":
        """Create the evaluator (this can be slow: it loads the models of Chemprop)
        :raises ValueError: if evaluators.py has no class with this name
        """
        module = importlib.import_module("evaluators")
        evaluator_class = getattr(module, self.class_name, None)
        if evaluator_class is None:
            raise ValueError(
                f"unknown evaluator {self.class_name!r}: there is no such class in evaluators.py"
            )
        argument = dict(self.argument)
        # Chemprop evaluators: all the files of the folder are models. Sorted, because
        # os.listdir has no defined order.
        models_path = argument.get("models_path")
        if models_path:
            argument["models_list"] = sorted(
                os.path.join(models_path, f)
                for f in os.listdir(models_path)
                if os.path.isfile(os.path.join(models_path, f))
            )
        return evaluator_class(argument)


@dataclass(frozen=True, slots=True)
class OutputConfig:
    """The [output] section"""

    logs_path: str
    results_path: str

    @classmethod
    def from_toml(cls, section: dict[str, Any]) -> "OutputConfig":
        _check_keys(
            section, "output", required={"logs_path", "results_path"}, optional=set()
        )
        return cls(**section)

    def create_directories(self) -> None:
        os.makedirs(self.logs_path, exist_ok=True)
        os.makedirs(self.results_path, exist_ok=True)


class Config:
    """
    The config of a run of one reaction, read from a toml file (see the module
    docstring for the file format)

    The sections are read-only attributes: ``input``, ``parameters``, ``evaluator``
    and ``output``.
    """

    __slots__ = ("_evaluator", "_input", "_output", "_parameters", "_toml_path")

    def __init__(self, toml_path: str, reaction_id: str) -> None:
        """
        :param toml_path: the toml config file
        :param reaction_id: the reaction to run. Its synthon files and SMARTS are
            looked up in the synthons folder of the config.
        :raises ValueError: if the file is not a valid config (the message names the
            file and the problem)
        :raises FileNotFoundError: if the file, the synthons folder or its
            subreactions table does not exist
        """
        if not toml_path.endswith(".toml"):
            raise ValueError(f"Invalid config file (expected .toml): {toml_path}.")
        raw = _read_toml(toml_path)
        try:
            unknown = raw.keys() - {"input", "parameters", "evaluator", "output"}
            if unknown:
                raise ValueError(f"unknown sections {sorted(unknown)}")
            self._input = InputConfig.from_toml(_section(raw, "input"), reaction_id)
            self._parameters = ParametersConfig.from_toml(_section(raw, "parameters"))
            self._evaluator = EvaluatorConfig.from_toml(_section(raw, "evaluator"))
            self._output = OutputConfig.from_toml(_section(raw, "output"))
        except ValueError as e:
            raise ValueError(f"{toml_path}: {e}") from e
        self._toml_path = toml_path

    @property
    def toml_path(self) -> str:
        return self._toml_path

    @property
    def input(self) -> InputConfig:
        return self._input

    @property
    def parameters(self) -> ParametersConfig:
        return self._parameters

    @property
    def evaluator(self) -> EvaluatorConfig:
        return self._evaluator

    @property
    def output(self) -> OutputConfig:
        return self._output

    @staticmethod
    def logs_path_of(toml_path: str) -> str:
        """The logs folder of a config file, without reading the rest of it (to set
        up the logging of a runner before any reaction is chosen)"""
        return Config._value_of(toml_path, "output", "logs_path")

    @staticmethod
    def results_path_of(toml_path: str) -> str:
        """The results folder of a config file, without reading the rest of it"""
        return Config._value_of(toml_path, "output", "results_path")

    @staticmethod
    def synthons_path_of(toml_path: str) -> str:
        """The synthons folder of a config file, without reading the rest of it"""
        return Config._value_of(toml_path, "input", "synthons_path")

    @staticmethod
    def _value_of(toml_path: str, section: str, key: str) -> Any:
        try:
            return _section(_read_toml(toml_path), section)[key]
        except (ValueError, KeyError) as e:
            raise ValueError(f"{toml_path}: [{section}] has no {key}") from e

    def __repr__(self) -> str:
        return f"Config({self._toml_path!r}, reaction_id={self._input.reaction_id!r})"
