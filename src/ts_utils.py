import datetime
import os
import shutil
import socket
import subprocess

import pandas as pd
from config import reaction_id_of_file
from loguru import logger
from reagent import Reagent
from tabulate import tabulate
from tqdm import tqdm


def format_elapsed(delta: datetime.timedelta) -> str:
    """
    Formats a timedelta as HH:MM:SS.cc (cc = hundredths of a second).
    """
    # Integer arithmetic only: total_seconds() % 1 gives e.g. 0.4499... for 450 ms
    hours, remainder = divmod(delta.days * 86400 + delta.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    centis = delta.microseconds // 10_000

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{centis:02d}"


def create_reagents(component_filename: str) -> list[Reagent]:
    """
    Creates a list of Reagents from a file
    :param component_filename: a smiles file containing the reagents
    :return: List of Reagents
    :raises ValueError: if a line can't be split into SMILES and name, or the SMILES
        can't be parsed (the message names the file and the line)
    """
    reagent_list = []
    with open(component_filename, "r", encoding="utf-8") as f:
        reaction_id = reaction_id_of_file(component_filename)
        for line_num, line in enumerate(f):
            if not line.strip():
                continue  # blank lines (e.g. at the end of the file) are ignored
            line_split = line.split()
            match line_split:
                case [smiles, reagent_name]:
                    pass
                case [smiles_0, smiles_1, reagent_name]:
                    smiles = f"{smiles_0} {smiles_1}"
                case _:
                    raise ValueError(
                        f"File {component_filename} has inappropriate values to unpack at line {line_num + 1}."
                    )

            try:
                reagent = Reagent(
                    name=reagent_name,
                    smiles=smiles,
                    reaction_id=reaction_id,
                )
            except ValueError as e:
                raise ValueError(
                    f"File {component_filename}, line {line_num + 1}: {e}"
                ) from e
            reagent_list.append(reagent)
    return reagent_list


def read_reagents(reagent_file_list: list[str]) -> tuple[str, list[list[Reagent]]]:
    """
    Read the reagents SMILES files of one reaction.
    :param reagent_file_list: a list of filenames containing reagents for the reaction. Each file contains SMILES
    strings for a single component of the reaction.
    :return: The reaction ID (str) and the reagents of the reaction: one list of
             reagents per file (component), in the order of the files.
    :raises ValueError: if the files do not belong to exactly one reaction (checked
        from the file names, before any file is read), or if a file is empty or has
        invalid content (see create_reagents)
    :raises FileNotFoundError: if a file does not exist
    """
    reaction_ids = {reaction_id_of_file(filename) for filename in reagent_file_list}
    if len(reaction_ids) != 1:
        raise ValueError(
            f"Exactly one reaction is supported per run, got {len(reaction_ids)}."
        )
    (reaction_id,) = reaction_ids

    components = []
    for component_filename in reagent_file_list:
        reagent_list_of_component = create_reagents(
            component_filename=component_filename
        )
        if not reagent_list_of_component:
            raise ValueError(f"File {component_filename} contains no reagents.")
        components.append(reagent_list_of_component)
    return reaction_id, components


@logger.catch(reraise=True)  # log the error, but let the caller handle the failure
def save_unique_csv(df: pd.DataFrame, save_path: str) -> str:
    """
    Save a dataframe to a CSV file with a suffix 'rep_0', 'rep_1', etc.

    The file is created exclusively ("x"), so two processes saving to the same base path
    can not pick the same suffix and overwrite each other.
    :param df: DataFrame to save
    :param save_path: Base path (e.g., 'results/a8sub1.csv')
    :return: Final path used for saving
    """
    base, ext = os.path.splitext(save_path)
    counter = 0

    while True:
        new_path = f"{base}_rep_{counter}{ext}"
        try:
            with open(new_path, "x", encoding="utf-8", newline="") as f:
                df.to_csv(f, index=False)
            return new_path
        except FileExistsError:
            counter += 1


def server_ip() -> str:
    """The first IP address of the server (the host name if it can't be determined)"""
    try:
        return subprocess.check_output(
            ["hostname", "--all-ip-addresses"], text=True
        ).split()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return socket.gethostname()


_MIN_SMILES_WIDTH = 10  # tabulate fails on a width below 1; a few characters stay readable


def prepare_tabulate(df: pd.DataFrame) -> str:
    """
    A text table of the results that fits the terminal: long SMILES are wrapped
    :param df: results with the columns score, SMILES and name
    :return: the table; only the header if ``df`` is empty. On a terminal too narrow
        for the other columns the table is wider than the terminal.
    """
    if df.empty:
        return tabulate(df, headers="keys", tablefmt="psql")
    index_len = max(len(str(index)) for index in df.index)
    name_len = max(len(name) for name in df["name"].astype(str))
    score_len = max(len(score) for score in df["score"].astype(str))
    terminal_width = shutil.get_terminal_size().columns
    smi_len = max(
        terminal_width - (index_len + score_len + name_len + 15), _MIN_SMILES_WIDTH
    )
    return tabulate(
        df,
        headers="keys",
        tablefmt="psql",
        maxcolwidths=[index_len, score_len, smi_len, name_len],
    )


def _hex_to_ansi_fg(hex_color):
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"\033[38;2;{r};{g};{b}m"


def progress_bar(iterable, desc, disable=None, colour="#F8F8F2", leave=True):
    """A coloured tqdm progress bar
    :param disable: True/False to hide/show it; None (default) shows it only when stderr
        is a terminal, so that log files and nohup.out do not fill up with bar updates
    """
    reset = "\033[0m"

    desc_color = _hex_to_ansi_fg("#BD93F9")
    stats_color = _hex_to_ansi_fg("#8BE9FD")

    bar_format = (
        "{desc} "
        "{percentage:3.0f}%|{bar}| "
        "{n_fmt}/{total_fmt} "
        f"{stats_color}[{{elapsed}}<{{remaining}}, {{rate_fmt}}]{reset}"
    )

    desc = f"{desc_color}{desc}:{reset}"

    return tqdm(
        iterable,
        desc=desc,
        disable=disable,
        colour=colour,
        leave=leave,
        bar_format=bar_format,
    )
