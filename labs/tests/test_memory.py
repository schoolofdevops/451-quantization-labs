import sys

import pytest

from quantkit.measure.memory import maxrss_to_bytes, peak_rss_bytes


def test_macos_reports_bytes():
    assert maxrss_to_bytes(1_000_000, "darwin") == 1_000_000


def test_linux_reports_kilobytes():
    assert maxrss_to_bytes(1000, "linux") == 1_024_000


def test_peak_of_a_child_grows_with_what_it_allocates():
    small = [sys.executable, "-c", "x = bytearray(1_000_000)"]
    big = [sys.executable, "-c", "x = bytearray(200_000_000)"]
    code_small, rss_small = peak_rss_bytes(small)
    code_big, rss_big = peak_rss_bytes(big)
    assert code_small == 0 and code_big == 0
    assert rss_big - rss_small > 150_000_000


def test_a_second_measurement_is_not_inflated_by_the_first():
    big = [sys.executable, "-c", "x = bytearray(200_000_000)"]
    small = [sys.executable, "-c", "x = bytearray(1_000_000)"]
    _, rss_big = peak_rss_bytes(big)
    _, rss_small = peak_rss_bytes(small)
    assert rss_small < rss_big - 150_000_000


def test_child_exit_code_is_returned():
    code, _ = peak_rss_bytes([sys.executable, "-c", "raise SystemExit(3)"])
    assert code == 3


def test_the_memory_of_the_measuring_process_is_not_counted():
    ballast = bytearray(300 * 2**20)          # on Linux a child's peak starts at its parent's resident size
    for page in range(0, len(ballast), 4096):
        ballast[page] = 1
    _, rss = peak_rss_bytes([sys.executable, "-c", "pass"])
    assert rss < 100_000_000


def test_a_missing_command_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        peak_rss_bytes(["no-such-command-451"])


def test_a_child_killed_by_a_signal_reports_a_negative_code():
    code, _ = peak_rss_bytes([sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"])
    assert code == -9
