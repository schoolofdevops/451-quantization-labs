"""Peak memory of a command, measured in a fresh child process."""

import os
import shutil
import subprocess
import sys

# The command is started by this small process, not by the caller. On Linux a child's high-water mark
# starts at the resident size of the process that started it, so a caller holding 300 MiB would be
# reported as the child's memory. Started from here, the smallest figure that can be reported is the
# size of a bare Python process, about 11 MiB.
_LAUNCHER = """
import os, sys
report = int(sys.argv[1])
os.set_inheritable(report, False)
pid = os.spawnvp(os.P_NOWAIT, sys.argv[2], sys.argv[2:])
_, status, usage = os.wait4(pid, 0)
os.write(report, f"{os.waitstatus_to_exitcode(status)} {usage.ru_maxrss}".encode())
"""


def maxrss_to_bytes(value, platform):
    """`ru_maxrss` is in bytes on macOS and in kilobytes on Linux."""
    return int(value) if platform == "darwin" else int(value) * 1024


def peak_rss_bytes(command, quiet=True):
    """Run `command` as a child process and return (exit code, peak resident memory in bytes).

    The figure belongs to this child only. A peak is a high-water mark: it never goes down, so
    every measurement needs its own process.
    """
    if shutil.which(command[0]) is None:
        raise FileNotFoundError(command[0])
    out = subprocess.DEVNULL if quiet else None
    read_end, write_end = os.pipe()
    launcher = [sys.executable, "-S", "-c", _LAUNCHER, str(write_end), *command]
    with subprocess.Popen(launcher, stdout=out, pass_fds=[write_end]) as proc:
        os.close(write_end)
        with os.fdopen(read_end) as report:
            code, maxrss = report.read().split()
    return int(code), maxrss_to_bytes(maxrss, sys.platform)


def run_peak(command, env=None):
    """Like `peak_rss_bytes`, and also return what the command printed.

    Returns (exit code, peak resident memory in bytes, standard output and error merged). `env` is the whole
    environment of the command (None: the caller's).
    """
    if shutil.which(command[0], path=(env or os.environ).get("PATH")) is None:
        raise FileNotFoundError(command[0])
    read_end, write_end = os.pipe()
    launcher = [sys.executable, "-S", "-c", _LAUNCHER, str(write_end), *command]
    with subprocess.Popen(launcher, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                          pass_fds=[write_end]) as proc:
        os.close(write_end)
        output = proc.communicate()[0].decode(errors="replace")
        with os.fdopen(read_end) as report:
            code, maxrss = report.read().split()
    return int(code), maxrss_to_bytes(maxrss, sys.platform), output
