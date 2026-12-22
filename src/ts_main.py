#!/usr/bin/env python
import argparse
import ctypes
import datetime
import gc
import os
import tempfile

import pandas as pd
import ts_utils
from config import Config
from loguru import logger
from thompson_sampling import ThompsonSampler
from ts_logger import init_logger


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Thompson Sampling single reaction run")
    parser.add_argument(
        "-c", "--config", type=str, required=True, help="Path to the config file"
    )
    parser.add_argument(
        "-r", "--reaction_id", type=str, required=True, help="Reaction to run"
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Print logs and progress bar to the terminal",
    )
    return parser.parse_args()


def _free_memory() -> None:
    """Run the garbage collector and give freed memory back to the OS (glibc only)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass  # not glibc (e.g. macOS, Windows, musl): nothing to trim


def _to_dataframe(results: list) -> pd.DataFrame:
    """Turn the (score, SMILES, name) results into a typed DataFrame"""
    return pd.DataFrame(results, columns=["score", "SMILES", "name"]).astype(
        {"score": "float64", "SMILES": "str", "name": "str"}
    )


def _save_results(df: pd.DataFrame, filename: str, label: str) -> str | None:
    """Save the results to a CSV file, never overwriting an existing file

    If the file can't be written (full disk, no permission, missing folder), the
    results are saved to the system temp directory instead, so that hours of
    computation are not lost, and the failure is reported to the caller.
    :param label: "Warmup" or "Search", used in the log messages
    :return: the filename the results were saved to, or None if saving failed
    """
    try:
        filename = ts_utils.save_unique_csv(df=df, save_path=filename)
    except OSError as e:
        logger.critical(f"{label} results can't be saved to: {filename}. Error: {e}")
        fallback = os.path.join(tempfile.gettempdir(), os.path.basename(filename))
        try:
            fallback = ts_utils.save_unique_csv(df=df, save_path=fallback)
            logger.warning(f"{label} results are saved to the fallback file: {fallback}.")
        except OSError as fallback_error:
            logger.critical(
                f"{label} results can't be saved to the fallback location either. "
                f"Error: {fallback_error}"
            )
        return None
    logger.success(f"{label} results are saved to: {filename}.")
    return filename


def _top_results(df: pd.DataFrame, ascending: bool, n: int = 10) -> pd.DataFrame:
    """The n best scores, one row per unique SMILES"""
    return (
        df.sort_values("score", ascending=ascending)
        .drop_duplicates(subset="SMILES")
        .head(n)
    )


@logger.catch(reraise=True)  # write errors to the log files too, then raise again
def run_ts(config: Config, verbose: bool = False) -> None:
    """
    Perform a Thompson sampling run
    :param config: the config of the run
    :param verbose: print logs and progress bar to the terminal
    :raises RuntimeError: if the warmup or search results could not be saved to the
        results folder. The run is completed first (and the results are written to a
        fallback file), so that the failure is not hidden behind exit code 0.
    """
    reaction_id = config.input.reaction_id
    config.output.create_directories()
    init_logger(
        logs_path=config.output.logs_path, reaction_id=reaction_id, verbose=verbose
    )
    with logger.contextualize(reaction_id=reaction_id):
        time_run_start = datetime.datetime.now()
        search_result_filename = os.path.join(
            config.output.results_path, reaction_id + ".csv"
        )
        warmup_result_filename = search_result_filename.replace(".csv", "_warmup.csv")
        # the best scores are the highest ones, unless the score is minimized
        ascending = config.parameters.minimize

        ts = ThompsonSampler(mode=config.parameters.ts_mode)
        ts.set_evaluator(evaluator=config.evaluator.create())
        ts.set_reactions(reactions_smarts=config.input.reactions_smarts)
        ts.read_reagents(reagent_file_list=list(config.input.reagent_files))

        # Number of iterations and logging frequency, given or as a percentage
        num_ts_iterations = config.parameters.resolve_num_ts_iterations(
            ts.get_num_prods()
        )
        logging_frequency = config.parameters.resolve_logging_frequency(
            num_ts_iterations
        )
        ts.set_logging_frequency(logging_frequency=logging_frequency)

        # Run the warmup phase to generate an initial set of scores for each reagent
        time_start = datetime.datetime.now()
        warmup_results = ts.warmup(num_warmup_trials=config.input.num_warmup_trials)
        time_end = datetime.datetime.now()
        logger.info(
            f"Warmup elapsed time: {ts_utils.format_elapsed(time_end - time_start)}."
        )

        # Write the warmup results to the disk
        warmup_out_df = _to_dataframe(warmup_results)
        failed_saves: list[str] = []
        if _save_results(warmup_out_df, warmup_result_filename, "Warmup") is None:
            failed_saves.append("warmup")

        # The best warmup results are only printed in verbose mode (when the search
        # found nothing), so the sorting is only done then.
        warmup_top = _top_results(warmup_out_df, ascending) if verbose else None

        # Free up memory
        del warmup_out_df
        _free_memory()

        # Run the search with TS
        time_start = datetime.datetime.now()
        search_result = ts.search(num_iterations=num_ts_iterations)
        time_end = datetime.datetime.now()
        logger.info(
            f"Search elapsed time: {ts_utils.format_elapsed(time_end - time_start)}."
        )
        total_evaluations = ts.evaluator.num_evaluations
        logger.info(
            f"Total stats | {total_evaluations:,d} evals | {total_evaluations / ts.get_num_prods():.3%} of total."
        )
        # Write the search results to the disk
        search_out_df = _to_dataframe(search_result)
        if _save_results(search_out_df, search_result_filename, "Search") is None:
            failed_saves.append("search")

        if verbose:
            search_top = _top_results(search_out_df, ascending)
            if not search_top.empty:
                print(ts_utils.prepare_tabulate(search_top))
            elif warmup_top is not None:
                print(ts_utils.prepare_tabulate(warmup_top))

        # Free up memory
        del search_out_df
        _free_memory()

        time_run_end = datetime.datetime.now()
        logger.info(
            f"Execution time {ts_utils.format_elapsed(time_run_end - time_run_start)}."
        )

        if failed_saves:
            raise RuntimeError(
                f"The {' and '.join(failed_saves)} results could not be saved to "
                f"{config.output.results_path}; see the log for the fallback files."
            )


def main() -> None:
    args = parse_arguments()
    config = Config(toml_path=args.config, reaction_id=args.reaction_id)
    run_ts(config=config, verbose=args.verbose)


if __name__ == "__main__":
    main()
