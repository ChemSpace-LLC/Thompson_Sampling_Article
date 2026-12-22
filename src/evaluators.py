import gc
from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
import ts_utils
from loguru import logger
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Mol, rdFingerprintGenerator


def _load_model(model_path: str) -> object:
    import torch
    from chemprop.models.model import MPNN

    # PyTorch >= 2.6 defaults to weights_only=True, which rejects the pickled
    # Chemprop/Lightning objects stored in model files. Chemprop calls
    # torch.load without exposing the flag, so default it to False while
    # loading. Only use model files from trusted sources.
    _orig_load = torch.load

    def _load_unrestricted(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_load(*args, **kwargs)

    torch.load = _load_unrestricted

    try:
        match model_path.split(".")[-1].lower():
            case "pt":
                return MPNN.load_from_file(model_path, map_location=torch.device("cpu"))
            case "ckpt":
                return MPNN.load_from_checkpoint(
                    model_path, map_location=torch.device("cpu")
                )
            case _:
                raise ValueError(
                    f"Unknown model file extension (expected .pt or .ckpt): {model_path}"
                )
    except Exception as e:
        logger.exception(f"Unable to load a model: {e}")
        raise
    finally:
        torch.load = _orig_load


class Evaluator(ABC):
    """Base class for all evaluators.

    The input type depends on the subclass: RDKit `Mol` objects for the
    fingerprint and descriptor evaluators, SMILES strings for Chemprop ones.
    On failure, `evaluate` returns np.nan (and `evaluate_warmup` puts np.nan
    at the failed positions) so callers can handle failures uniformly.
    """

    num_evaluations: int = 0
    # True if the evaluator expects SMILES strings, False if it expects RDKit Mols
    takes_smiles: bool = False

    @abstractmethod
    def evaluate(self, item) -> float:
        pass

    @abstractmethod
    def evaluate_warmup(self, items: list) -> np.ndarray:
        pass


class FPEvaluator(Evaluator):
    """An evaluator class that calculates a fingerprint Tanimoto to a reference molecule.

    `num_evaluations` counts evaluation attempts, including failed ones.
    """

    def __init__(self, argument):

        self.ref_fp_generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=int(argument["radius"]), fpSize=int(argument["fpSize"])
        )
        query_mol = Chem.MolFromSmiles(argument["query_smiles"])
        if query_mol is None:
            raise ValueError(f"Invalid query SMILES: {argument['query_smiles']!r}")
        self.ref_fp = self.ref_fp_generator.GetFingerprint(query_mol)
        self.num_evaluations = 0

    def _tanimoto(self, mol: Mol) -> float:
        mol_fp = self.ref_fp_generator.GetFingerprint(mol)
        return DataStructs.TanimotoSimilarity(self.ref_fp, mol_fp)

    def evaluate(self, mol: Mol) -> float:

        self.num_evaluations += 1
        try:
            return self._tanimoto(mol)
        except Exception as e:
            logger.exception(f"Failed to calculate Tanimoto for molecule: {e}")
            return np.nan

    def evaluate_warmup(self, mol_list: list[Mol]) -> np.ndarray:

        self.num_evaluations += len(mol_list)
        results = []
        for mol in mol_list:
            try:
                results.append(self._tanimoto(mol))
            except Exception as e:
                logger.exception(f"Failed to calculate Tanimoto in warmup: {e}")
                results.append(np.nan)
        return np.array(results, dtype=np.float64)


class _ChempropBase(Evaluator):
    """Shared logic for all Chemprop evaluators (single model or ensemble).

    Input is a SMILES string (or a list of them for warmup). The score is the
    mean prediction over all models. On failure, `np.nan` is returned (for the
    whole failed chunk in warmup) and the error is logged.
    `num_evaluations` counts evaluation attempts, including failed ones.
    """

    takes_smiles = True
    WARMUP_CHUNK_SIZE = 12000

    def __init__(self, model_paths: list[str]):
        from chemprop import featurizers
        from lightning import pytorch as pl

        self.mpnns = tuple(_load_model(path) for path in model_paths)
        self.num_evaluations = 0
        self.featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
        self.trainer = pl.Trainer(
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            accelerator="cpu",
            devices=1,
            inference_mode=True,
        )

    def _score(self, smiles_list, progress_label: str | None = None) -> np.ndarray:
        """Return a flat float64 array with the model-averaged score per SMILES.

        Raises on any failure; callers turn that into np.nan.
        """
        from chemprop import data

        n = len(smiles_list)
        smiles_iter, models = smiles_list, self.mpnns
        if progress_label is not None:
            smiles_iter = ts_utils.progress_bar(
                smiles_list, desc=f"Making datapoints from SMILES {progress_label}"
            )
            models = ts_utils.progress_bar(
                self.mpnns, desc=f"Evaluating datapoints {progress_label}"
            )

        smiles_dataset = None
        try:
            smiles_datapoint = [data.MoleculeDatapoint.from_smi(smi) for smi in smiles_iter]
            smiles_dataset = data.MoleculeDataset(
                smiles_datapoint, featurizer=self.featurizer
            )
            smiles_dataloader = data.build_dataloader(
                smiles_dataset, shuffle=False, batch_size=1
            )
            per_model = []
            for model in models:
                predictions = np.array(
                    self.trainer.predict(model, smiles_dataloader), dtype="float64"
                )
                if predictions.size != n:
                    raise ValueError(
                        f"Expected {n} predictions per model, got {predictions.size}. "
                        "Models with several outputs are not supported."
                    )
                per_model.append(predictions.reshape(-1))
            return np.mean(per_model, axis=0, dtype="float64")
        finally:
            # clearing memory
            if smiles_dataset is not None and hasattr(smiles_dataset, "clear_cache"):
                smiles_dataset.clear_cache()  # absent in older chemprop
            gc.collect()

    def evaluate(self, smiles: str) -> float:

        self.num_evaluations += 1
        try:
            return float(self._score([smiles])[0])
        except Exception as e:
            logger.exception(f"Failed to evaluate {smiles!r}: {e}")
            return np.nan

    def evaluate_warmup(self, smiles_list: list) -> np.ndarray:

        n = len(smiles_list)
        self.num_evaluations += n
        if n == 0:
            return np.empty(0, dtype="float64")
        split_num = max(1, round(n / self.WARMUP_CHUNK_SIZE))
        results = []
        for batch_id, batch in enumerate(np.array_split(smiles_list, split_num), 1):
            try:
                results.append(self._score(batch, f"{batch_id} / {split_num}"))
            except Exception as e:
                logger.exception(
                    f"Failed to evaluate warmup chunk {batch_id} / {split_num} "
                    f"({len(batch)} molecules, set to NaN). If this is an assertion "
                    f"error, check the chemprop version used for model training: {e}"
                )
                results.append(np.full(len(batch), np.nan))
        return np.concatenate(results)


class ChempropEvaluator(_ChempropBase):
    """An evaluator class that predicts a score based on a single trained Chemprop model
    (regression or classification: both give a plain number from `predict`)."""

    def __init__(self, argument):
        super().__init__([argument["model_path"]])


class ChempropEnsembleEvaluator(_ChempropBase):
    """An evaluator class that predicts a score based on an ensemble of trained Chemprop models
    (regression or classification), averaging the predictions."""

    def __init__(self, argument):
        super().__init__(list(argument["models_list"]))


# Old names, kept so existing configs, the UI and scripts keep working.
ChempropRegressorEvaluator = ChempropEvaluator
ChempropClassifierEvaluator = ChempropEvaluator
ChempropEnsembleRegressorEvaluator = ChempropEnsembleEvaluator
ChempropEnsembleClassifierEvaluator = ChempropEnsembleEvaluator


class RDKitDescriptorEvaluator(Evaluator):
    """
    Abstract Base Class for all RDKit-based descriptors.
    Shared logic for tracking and batching lives here.
    """

    def __init__(self, descriptor_func: Callable[[Mol], float], name: str):
        self.descriptor_func = descriptor_func
        self.name = name
        self.num_evaluations = 0

    def evaluate(self, mol: Mol) -> float:

        self.num_evaluations += 1
        try:
            return self.descriptor_func(mol)
        except Exception:
            logger.exception(f"Failed to calculate {self.name} in search.")
            return np.nan

    def evaluate_warmup(self, mol_list: list[Mol]) -> "np.ndarray":

        self.num_evaluations += len(mol_list)
        results = []
        for mol in ts_utils.progress_bar(mol_list, desc="Evaluating datapoints"):
            try:
                results.append(self.descriptor_func(mol))
            except Exception:
                logger.exception(f"Failed to calculate {self.name} in warmup.")
                results.append(np.nan)
        return np.array(results, dtype=np.float64)


class LogPEvaluator(RDKitDescriptorEvaluator):
    """Evaluator for Lipophilicity (LogP)."""

    def __init__(self, argument=None):

        super().__init__(descriptor_func=Descriptors.MolLogP, name="LogP")


class MWEvaluator(RDKitDescriptorEvaluator):
    """Evaluator for Molar Weight."""

    def __init__(self, argument=None):

        super().__init__(descriptor_func=Descriptors.ExactMolWt, name="MolWt")
