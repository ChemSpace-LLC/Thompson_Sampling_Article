import os
import sys
import psutil

from loguru import logger

_CURRENT_PROC = psutil.Process(os.getpid())


def get_format(is_terminal: bool, include_ram: bool = False):
    def wrap(tag, value):
        """Helper to apply Loguru color tags only if is_terminal is True."""
        return f"<{tag}>{value}</{tag}>" if is_terminal else value

    components = [
        wrap("green", "{time:YYYY-MM-DD HH:mm:ss}"),
        wrap("level", "{level:<8}"),
        wrap("cyan", "{extra[name_func]}"),
        wrap("green", "{extra[rid]}"),
    ]

    # Optional metadata
    if include_ram:
        components.append(wrap("cyan", "[{extra[ram]}]"))

    metadata_string = " | ".join(components)
    message_string = wrap("level", "{message}")

    return f"{metadata_string} - {message_string}"


TERM_FMT = get_format(is_terminal=True, include_ram=True)
FILE_FMT = get_format(is_terminal=False, include_ram=True)


def _patch_record(record):
    padding_width = 39
    name_func = f"{record['name']}:{record['function']}"

    ram_usage_gb = _CURRENT_PROC.memory_info().rss / (1024**3)

    rid = record["extra"].get("reaction_id")

    record["extra"]["name_func"] = f"{name_func:<{padding_width}}"

    # messages logged outside of a reaction have no reaction_id
    record["extra"]["rid"] = f"[{rid}]" if rid else "[global]"

    record["extra"]["ram"] = f"{ram_usage_gb:.2f}GB"


def init_logger(logs_path: str, reaction_id: str, verbose: bool):
    logger.remove()

    GENERAL = os.path.join(logs_path, "general")
    INDIVIDUAL = os.path.join(logs_path, "individual")
    os.makedirs(GENERAL, exist_ok=True)
    os.makedirs(INDIVIDUAL, exist_ok=True)

    logger.configure(patcher=_patch_record)

    if verbose:
        logger.add(
            sys.stdout,
            colorize=True,
            format=TERM_FMT,
            level="DEBUG",
            enqueue=True,
        )
    logger.add(
        os.path.join(GENERAL, "all_levels.log"),
        format=FILE_FMT,
        level="DEBUG",
        rotation="500 MB",
        enqueue=True,
    )
    logger.add(
        os.path.join(INDIVIDUAL, reaction_id + ".log"),
        format=FILE_FMT,
        level="DEBUG",
        rotation="100 MB",
        enqueue=True,
    )

    for level in ["DEBUG", "INFO", "WARNING", "ERROR", "SUCCESS", "CRITICAL"]:
        logger.add(
            os.path.join(GENERAL, f"{level.lower()}.log"),
            format=FILE_FMT,
            level=level,
            filter=lambda record, lvl=level: record["level"].name == lvl,
            rotation="500 MB",
            enqueue=True,
        )


def init_logger_ts_parallel_run(logs_path: str, verbose: bool):
    logger.remove()

    GENERAL = os.path.join(logs_path, "general")
    os.makedirs(GENERAL, exist_ok=True)

    logger.configure(patcher=_patch_record)

    if verbose:
        logger.add(
            sys.stdout,
            colorize=True,
            format=TERM_FMT,
            level="DEBUG",
            enqueue=True,
        )
    logger.add(
        os.path.join(GENERAL, "parallel_logs.log"),
        format=FILE_FMT,
        level="DEBUG",
        rotation="100 MB",
        enqueue=True,
    )
