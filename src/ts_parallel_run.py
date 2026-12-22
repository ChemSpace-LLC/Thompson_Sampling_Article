import argparse
import datetime
import os
import shutil
import signal
import subprocess
import sys
import time
from multiprocessing import Manager, Pool, Process
from typing import Any, NamedTuple

import psutil
import ts_utils
from config import Config, reaction_id_of_file
from loguru import logger
from ts_logger import init_logger_ts_parallel_run
from ts_utils import format_elapsed

# ts_main.py lies next to this file, wherever the folder is called or run from
SRC_PATH = os.path.dirname(os.path.abspath(__file__))
TS_MAIN_PATH = os.path.join(SRC_PATH, "ts_main.py")
# the optional .env file lies in the repository, next to .env.example
ENV_PATH = os.path.join(os.path.dirname(SRC_PATH), ".env")

try:
    from dotenv import load_dotenv

    load_dotenv(ENV_PATH)  # a variable that is already set is not overwritten
except ImportError:
    pass  # python-dotenv is optional; fall back to the process environment


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        raise ValueError(
            f"The environment variable {name} must be a number, got {value!r}."
        ) from None


CRITICAL_RAM = _env_float("CRITICAL_RAM", 87.5)  # Critical RAM usage in %
# Reasonable RAM usage in % (defaults to CRITICAL_RAM - 10)
REASONABLE_RAM = _env_float("REASONABLE_RAM", CRITICAL_RAM - 10)
CRITICAL_DISK = _env_float("CRITICAL_DISK", 90.0)  # Critical disk usage in %
CPU_BUSY_PERCENT = 90.0  # a core that is busier than this is not used for a job
# psutil measures the load of the cores over this time. A call without a time window
# returns 0.0 for every core, so the busy cores can not be told from the free ones.
CPU_SAMPLE_SECONDS = 0.5
# the watchdog reports the workers when their number changes, and at least this often
WATCHDOG_LOG_SECONDS = 60


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parallel run of the ts_main.py script"
    )
    parser.add_argument(
        "-n",
        "--num_processes",
        type=int,
        required=True,
        help="Number of processes to run",
    )
    parser.add_argument(
        "-c", "--config", type=str, required=True, help="Path to the config file"
    )
    parser.add_argument(
        "-o", "--order", type=str, default=None, help="Path to the order file"
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Print logs and progress bar to the terminal",
    )
    return parser.parse_args()


def kill_by_pid(pid: int) -> None:
    try:
        proc = psutil.Process(pid)
        proc.terminate()
    except psutil.NoSuchProcess:
        logger.warning(f"PID {pid} no longer exists.")
    except psutil.AccessDenied:
        logger.error(f"Terminating PID {pid} failed: Operation not permitted.")
    except Exception as e:
        logger.error(f"An unexpected error occurred for PID {pid}: {e}")


def job_processes(parent: psutil.Process) -> list[psutil.Process]:
    """The jobs (processes that run ts_main.py) among the descendants of ``parent``"""
    jobs = []
    for proc in parent.children(recursive=True):
        try:
            if TS_MAIN_PATH in proc.cmdline():
                jobs.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return jobs


def terminate_exec(parent_pid: int | None = None) -> None:
    """Terminate the jobs of this runner, and only those: ts_main.py processes of another
    runner, or of a run started by hand, are left alone.

    Call it while the pool is alive: the jobs are orphaned, and no longer descendants of
    the runner, once their worker is gone.
    :param parent_pid: the process of the runner (default: the current process)
    """
    parent = psutil.Process(parent_pid if parent_pid is not None else os.getpid())
    for proc in job_processes(parent):
        kill_by_pid(proc.pid)


def get_reaction_id_order(
    order_filename: str | None, config_filename: str
) -> list[str]:
    try:
        if order_filename is None:
            raise FileNotFoundError("no order file is given")
        with open(order_filename, "r") as order:
            # Accept both "a1sub1" and "a1sub1.toml" style entries; skip blank lines
            reaction_ids = [
                os.path.basename(ln.strip()).removesuffix(".toml")
                for ln in order
                if ln.strip()
            ]
            return reaction_ids
    except FileNotFoundError:
        synthons_path = Config.synthons_path_of(config_filename)
        reason = (
            "No order file is given"
            if order_filename is None
            else f"The file {order_filename} does not exist"
        )
        logger.warning(
            f"{reason}. All reactions with files in the {synthons_path} directory will be executed in alphabetical order."
        )

        synthon_files = [
            os.path.join(synthons_path, f)
            for f in os.listdir(synthons_path)
            if f.endswith(".smi")
        ]

        # Check if there are any files
        if not synthon_files:
            logger.error(
                f"There are no synthon files in the {synthons_path} directory."
            )
            sys.exit(1)

        # the id can contain underscores (synthon_m_68cbbsub1_1.smi -> m_68cbbsub1)
        reaction_ids = sorted({reaction_id_of_file(f) for f in synthon_files})
        return reaction_ids
    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}")
        sys.exit(1)


def watchdog_log_due(
    now: float,
    last_logged: float | None,
    worker_count: int,
    last_worker_count: int | None,
    interval: float = WATCHDOG_LOG_SECONDS,
) -> bool:
    """Whether the watchdog reports the workers now: when their number changed, and
    otherwise once per ``interval`` seconds (it used to report every 2 seconds)"""
    return (
        last_logged is None
        or worker_count != last_worker_count
        or now - last_logged >= interval
    )


def ram_watchdog(activity: Any) -> None:
    parent_process = psutil.Process(os.getppid())
    last_logged: float | None = None
    last_worker_count: int | None = None

    while activity.value:
        sys_mem = psutil.virtual_memory()
        if sys_mem.percent > CRITICAL_RAM:
            logger.critical("RAM limit exceeded. Terminating ts_main processes...")
            terminate_exec(parent_process.pid)
            return

        workers = job_processes(parent_process)
        now = time.monotonic()
        if workers and watchdog_log_due(
            now, last_logged, len(workers), last_worker_count
        ):
            worker_memory_bytes = 0
            for worker in workers:
                try:
                    worker_memory_bytes += worker.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            worker_gb = worker_memory_bytes / (1024**3)
            logger.info(
                f"{len(workers)} workers active | Total Worker RAM: {worker_gb:.2f}GB | System RAM: {sys_mem.percent}%"
            )
            last_logged, last_worker_count = now, len(workers)

        for _ in range(20):
            if not activity.value:
                return
            time.sleep(0.1)


SKIPPED = None  # the exit code of a job that was not started


class Job(NamedTuple):
    """One job of the pool: a reaction, and the objects shared by all the jobs"""

    job_id: str
    config_filename: str
    verbose: bool
    available_cores: Any  # shared list of the cores that are free
    lock: Any
    jobs_tracker: Any  # shared counter: jobs that are not finished
    success_tracker: Any  # shared counter: jobs that succeeded


def describe_returncode(returncode: int) -> tuple[str, str]:
    """The log level and the outcome of a job, from the return code of its process

    A negative return code means that the process was killed by that signal. A code of
    128 + n is what a shell reports for a process killed by signal n.
    """
    if returncode == 0:
        return "SUCCESS", "done"
    signal_number = None
    if returncode < 0:
        signal_number = -returncode
    elif returncode in (130, 137, 143):
        signal_number = returncode - 128
    if signal_number is None:
        return "CRITICAL", "failed"
    try:
        signal_name = signal.Signals(signal_number).name
    except ValueError:
        signal_name = f"signal {signal_number}"
    outcome = {
        "SIGINT": "interrupted",
        "SIGKILL": "killed",
        "SIGTERM": "terminated",
    }.get(signal_name, f"killed by {signal_name}")
    return "WARNING", outcome


def run_script(job: Job) -> tuple[str, int | None]:
    """Run ts_main.py for one reaction, on a free core
    :return: the job id, and the exit code of ts_main.py: negative if it was killed by a
        signal, and None if the job was skipped (no free core, or not enough RAM)
    """
    core = None
    with job.lock:
        if job.available_cores and psutil.virtual_memory().percent <= REASONABLE_RAM:
            core = job.available_cores.pop(0)

    try:
        if core is None:
            logger.warning(
                f"Job {job.job_id} skipped: No available cores or RAM pressure."
            )
            return job.job_id, SKIPPED

        pid = os.getpid()
        logger.info(f"Process {pid} (core {core}, job {job.job_id}) started.")
        # A list of arguments, without a shell: nothing needs quoting, and the job runs
        # with the interpreter of this runner and not with the first `python` of PATH.
        command = [
            "taskset",
            "-c",
            str(core),
            sys.executable,
            TS_MAIN_PATH,
            "--config",
            job.config_filename,
            "--reaction_id",
            job.job_id,
        ]
        if job.verbose:
            command.append("--verbose")
        returncode = subprocess.run(command, check=False).returncode

        level, outcome = describe_returncode(returncode)
        logger.log(
            level,
            f"Process {pid} (core {core}, job {job.job_id}) {outcome} (exit code {returncode}).",
        )
        if returncode == 0:
            with job.lock:
                job.success_tracker.value += 1
        return job.job_id, returncode
    finally:
        # only a core that was taken is given back, and every job is counted once
        with job.lock:
            job.jobs_tracker.value -= 1
            if core is not None:
                job.available_cores.append(core)
        logger.complete()


def pick_cores(
    cpu_usage: list[float], num_processes: int, busy_percent: float = CPU_BUSY_PERCENT
) -> list[int]:
    """The least busy cores, at most ``num_processes`` of them; cores that are busier
    than ``busy_percent`` are never picked
    :param cpu_usage: the load of every core in %, as measured by psutil
    """
    by_usage = sorted(enumerate(cpu_usage), key=lambda core: core[1])
    free = [core for core, usage in by_usage if usage < busy_percent]
    return free[:num_processes]


def existing_ancestor(path: str) -> str:
    """The path, or its closest parent that exists: the folders of the outputs are only
    created by the jobs, but the disk they are on can be checked before"""
    path = os.path.abspath(path)
    while not os.path.exists(path):
        path = os.path.dirname(path)
    return path


def save_rerun_file(path: str, run_ids: list[str], to_rerun: list[str]) -> list[str]:
    """Write the reactions to rerun to ``path``, the file to give to -o, and return them

    The reactions of earlier runs that were not part of this run stay in the file, so
    that a rerun of some of them does not lose the others. A reaction leaves the file
    when it succeeds in a run, and the file is removed when nothing is left to rerun.
    :param run_ids: the reactions of this run
    :param to_rerun: the reactions of this run that did not succeed: they failed, were
        skipped or interrupted, or were never started
    """
    previous = []
    if os.path.isfile(path):
        with open(path, "r") as f:
            previous = [line.strip() for line in f if line.strip()]
    this_run = set(run_ids)
    remaining = list(
        dict.fromkeys([job for job in previous if job not in this_run] + to_rerun)
    )
    if remaining:
        with open(path, "w") as f:
            f.writelines(f"{job}\n" for job in remaining)
        logger.info(
            f"Saved {len(remaining)} reactions to rerun to {path} ({len(to_rerun)} from this run). Use this file with the -o flag to rerun them."
        )
    elif os.path.isfile(path):
        os.remove(path)
        logger.info(
            f"Everything succeeded: removed the old list of reactions to rerun, {path}."
        )
    return remaining


def main(args: argparse.Namespace) -> None:
    num_processes = args.num_processes
    config_filename = args.config
    order_filename = args.order
    verbose = args.verbose

    # Check the inputs first. The logger needs the logs path of the config, so until it
    # is set up the problems are reported on stderr.
    if not os.path.isfile(config_filename):
        sys.exit(f"The config file {config_filename} does not exist.")
    try:
        logs_path = Config.logs_path_of(config_filename)
        results_path = Config.results_path_of(config_filename)
    except ValueError as e:
        sys.exit(f"Invalid config file: {e}")
    init_logger_ts_parallel_run(logs_path=logs_path, verbose=verbose)

    reaction_ids = get_reaction_id_order(order_filename, config_filename)
    if not reaction_ids:
        logger.error(f"There are no reactions to run: {order_filename} is empty.")
        sys.exit(1)

    if shutil.which("taskset") is None:
        logger.error("The command taskset is not available: it pins the jobs to cores.")
        sys.exit(1)

    server = ts_utils.server_ip()

    # Check if the system has enough cores
    n_cores = psutil.cpu_count() or 0
    if n_cores - 1 < num_processes:
        logger.error(
            f"The system {server} does not have enough cores. The number of cores is {n_cores}. Note that 1 core is allocated to RAM watchdog."
        )
        sys.exit(1)

    # Check if the system's RAM is not full
    ram_percentage = psutil.virtual_memory().percent
    if ram_percentage > CRITICAL_RAM:
        logger.error(f"The system's {server} RAM is almost full {ram_percentage:.2f}%.")
        sys.exit(1)

    # Check if the disks that the results and the logs are written to are not full
    for output_path in (results_path, logs_path):
        disk_usage = psutil.disk_usage(existing_ancestor(output_path)).percent
        if disk_usage > CRITICAL_DISK:
            logger.error(
                f"The disk space of {output_path} on {server} is almost full {disk_usage:.2f}%."
            )
            sys.exit(1)

    # The load of the cores, over a time window (see CPU_SAMPLE_SECONDS)
    cpu_usage = psutil.cpu_percent(percpu=True, interval=CPU_SAMPLE_SECONDS)
    matched_ids = pick_cores(cpu_usage, num_processes)

    if len(matched_ids) < args.num_processes:
        logger.error(
            f"Insufficient cores. Found {len(matched_ids)}, need {args.num_processes}."
        )
        sys.exit(1)

    with Manager() as manager:
        lock = manager.Lock()  # Lock for synchronization
        available_cores = manager.list(matched_ids)
        jobs_tracker = manager.Value("i", len(reaction_ids))
        success_tracker = manager.Value("i", 0)

        activity = manager.Value("b", True)
        watchdog = Process(target=ram_watchdog, args=(activity,), daemon=True)
        watchdog.start()

        common_args = (
            config_filename,
            verbose,
            available_cores,
            lock,
            jobs_tracker,
            success_tracker,
        )

        tasks = [Job(job_id, *common_args) for job_id in reaction_ids]
        succeeded: set[str] = set()
        total_jobs = len(reaction_ids)
        time_start = datetime.datetime.now()

        try:
            with Pool(processes=num_processes) as pool:
                try:
                    # Run the processes asynchronously
                    for job_id, exit_code in pool.imap_unordered(run_script, tasks):
                        outcome = (
                            "skipped" if exit_code is None else f"exit code {exit_code}"
                        )
                        logger.debug(f"Job {job_id} finished: {outcome}.")
                        if exit_code == 0:
                            succeeded.add(job_id)
                except BaseException:
                    # Stop the jobs while their workers are alive: the pool kills the
                    # workers when this block is left, and the jobs would be orphans.
                    terminate_exec()
                    raise

        except KeyboardInterrupt:
            remaining = jobs_tracker.value
            total = len(tasks)
            user = psutil.Process().username()

            logger.warning(f"Thompson Sampling was terminated by {user} via Ctrl+C.")
            logger.warning(
                f"{remaining}/{total} jobs pending. Total elapsed time {format_elapsed(datetime.datetime.now() - time_start)}."
            )

        except Exception as e:
            remaining = jobs_tracker.value
            total = len(tasks)

            logger.error(f"Execution failed due to an error: {e}")
            logger.warning(
                f"{remaining}/{total} jobs pending. Total elapsed time {format_elapsed(datetime.datetime.now() - time_start)}."
            )

        else:
            successful = success_tracker.value
            failed = total_jobs - successful

            if successful == total_jobs:
                logger.success(
                    f"All {total_jobs} jobs completed successfully! Total elapsed time {format_elapsed(datetime.datetime.now() - time_start)}."
                )
            else:
                logger.error(
                    f"Processing finished: {successful}/{total_jobs} successful, {failed} failed/terminated. Total elapsed time {format_elapsed(datetime.datetime.now() - time_start)}."
                )

        finally:
            activity.value = False
            if watchdog.is_alive():
                watchdog.terminate()
                watchdog.join()

            # everything that did not succeed: failed, skipped, interrupted, never started
            to_rerun = [job_id for job_id in reaction_ids if job_id not in succeeded]
            save_rerun_file(
                os.path.join(logs_path, "failed_reactions_order.txt"),
                reaction_ids,
                to_rerun,
            )

            logger.complete()
            if success_tracker.value < total_jobs:
                sys.exit(1)


if __name__ == "__main__":
    args = parse_arguments()
    main(args)
