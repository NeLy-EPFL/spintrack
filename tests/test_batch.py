"""Batches of videos: reruns after an interruption, and failures the rest outlive."""

import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

import spintrack.io.sources
from spintrack.cli import _invoke, main
from spintrack.io.parquet import ParquetWriter
from spintrack.io.recorders import TerminalRecorder
from spintrack.tracker import Tracker

SAMPLE = Path(__file__).parents[1] / "examples" / "sample" / "config.toml"
VIDEO = SAMPLE.parent / "sample.mp4"


def run_sample(out, *extra):
    argv = ["run", str(SAMPLE), "--max-frames", "20", "--out", str(out), "--no-live"]
    return main([*argv, *extra])


def stamps(folder):
    return {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}


def summary(folder):
    return json.loads((folder / "summary.json").read_text())


def test_a_rerun_tracks_again_only_what_did_not_finish(tmp_path):
    out = tmp_path / "out"
    # A run that fails before its first frame leaves no summary: it did not finish.
    missing = tmp_path / "missing.npz"
    assert run_sample(out, "--set", f"tracking.initial_map={missing}") == 1
    names = {"tracks.parquet", "log.txt", "config.toml"}
    assert {p.name for p in out.iterdir()} == names
    # Run again, even with other settings, it is tracked again.
    assert run_sample(out, "--debug-video", "--save-map") == 0
    assert summary(out)["run"]["ended"] == "max_frames"
    before = stamps(out)
    # Finished, and asked the same: nothing to do.
    assert run_sample(out, "--debug-video", "--save-map") == 0
    assert stamps(out) == before
    # Finished, and asked otherwise: refused unless forced.
    assert run_sample(out, "--set", "tracking.window_px=80") == 1
    assert stamps(out) == before
    assert run_sample(out, "--set", "tracking.window_px=80", "--force") == 0
    # Forced, the run leaves none of the earlier run's files, not only its own.
    names = {"tracks.parquet", "summary.json", "log.txt", "config.toml"}
    assert {p.name for p in out.iterdir()} == names
    assert pl.read_parquet(out / "tracks.parquet").height == 20
    # A dry run says what a run would do, and does nothing.
    assert run_sample(tmp_path / "new", "--dry-run") == 0
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_a_run_cut_off_keeps_what_it_tracked(tmp_path, monkeypatch, error):
    out = tmp_path / "out"
    process_frame = Tracker.process_frame

    def cut_off(self, *args):
        if self.frame == 10:
            raise error
        return process_frame(self, *args)

    with monkeypatch.context() as patch:
        patch.setattr(Tracker, "process_frame", cut_off)
        assert run_sample(out, "--save-map") == (
            130 if error is KeyboardInterrupt else 1
        )
    names = {"tracks.parquet", "summary.json", "log.txt", "config.toml", "map.npz"}
    assert {p.name for p in out.iterdir()} == names
    assert pl.read_parquet(out / "tracks.parquet").height == 10
    ended = "interrupted" if error is KeyboardInterrupt else "failed"
    assert summary(out)["run"]["ended"] == ended
    assert summary(out)["quality"]["checks"]["video"] == f"{ended} after 10 frames"
    # It is still not a finished run: asked again, it is tracked again.
    assert run_sample(out) == 0
    assert summary(out)["run"]["ended"] == "max_frames"


def test_a_second_ctrl_c_does_not_cut_the_closing_short(tmp_path, monkeypatch):
    process_frame, close = Tracker.process_frame, ParquetWriter.close

    def interrupted(self, *args):
        if self.frame == 10:
            signal.raise_signal(signal.SIGINT)
        return process_frame(self, *args)

    def interrupted_again(self):
        signal.raise_signal(signal.SIGINT)
        close(self)

    monkeypatch.setattr(Tracker, "process_frame", interrupted)
    monkeypatch.setattr(ParquetWriter, "close", interrupted_again)
    out = tmp_path / "out"
    assert run_sample(out) == 130
    assert {p.name for p in out.iterdir()} == {
        "tracks.parquet", "summary.json", "log.txt", "config.toml"
    }  # fmt: skip
    assert summary(out)["run"]["ended"] == "interrupted"


@pytest.mark.skipif(os.name == "nt", reason="sends signals as POSIX has them")
def test_ctrl_c_held_down_does_not_cost_the_records(tmp_path):
    """In a process of its own: polars hooks Ctrl-C when a run first imports it."""
    script = """
import os, signal, sys, threading, time
from spintrack.cli import main
from spintrack.tracker import Tracker

process_frame, out = Tracker.process_frame, sys.argv[1]

def hold_down():
    while not os.path.exists(out + "/summary.json"):
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.001)

def interrupted(self, *args):
    if self.frame == 10:
        threading.Thread(target=hold_down).start()
        time.sleep(1)
    return process_frame(self, *args)

Tracker.process_frame = interrupted
sys.exit(main(["run", sys.argv[2], "--out", out, "--no-live"]))
"""
    out = tmp_path / "out"
    argv = [sys.executable, "-c", script, str(out), str(SAMPLE)]
    ran = subprocess.run(argv, capture_output=True, text=True, timeout=60, check=False)
    names = {"tracks.parquet", "summary.json", "log.txt", "config.toml"}
    assert {p.name for p in out.iterdir()} == names, ran.stderr
    assert summary(out)["run"]["ended"] == "interrupted"


def test_a_stream_that_cannot_close_does_not_cost_the_records(tmp_path, monkeypatch):
    def close(self):
        raise BrokenPipeError("the reader is gone")

    monkeypatch.setattr(TerminalRecorder, "close", close)
    out = tmp_path / "out"
    assert run_sample(out, "--print") == 1
    assert pl.read_parquet(out / "tracks.parquet").height == 20
    assert not (out / "run.lock").exists()


def test_a_folder_of_files_spintrack_did_not_write_is_kept(tmp_path, caplog):
    """An `--out` folder of the user's own is refused, not emptied."""
    out = tmp_path / "trial"
    out.mkdir()
    (out / "config.toml").write_text("# the rig's own config\n")
    (out / "map.npz").write_bytes(b"not a map")
    before = stamps(out)
    with caplog.at_level(logging.ERROR, logger="spintrack"):
        assert run_sample(out) == 1
    assert stamps(out) == before
    assert "files spintrack did not write" in caplog.records[0].getMessage()
    # A run's own config, by its header, is replaced.
    assert run_sample(out, "--force") == 0
    assert run_sample(out, "--set", "tracking.window_px=80") == 1  # finished, other
    (out / "summary.json").unlink()  # as an interruption leaves it
    assert run_sample(out, "--set", "tracking.window_px=80") == 0


def test_a_run_never_deletes_the_map_it_starts_from(tmp_path):
    """`--force` replaces an earlier run's files, but not one this run reads."""
    out = tmp_path / "out"
    assert run_sample(out, "--save-map") == 0
    assert run_sample(
        out, "--save-map", "--force", "--set", f"tracking.initial_map={out / 'map.npz'}"
    ) == 0  # fmt: skip
    assert (out / "map.npz").exists()  # read first, written again at the end


def test_a_video_replaced_at_its_path_is_tracked_again(tmp_path):
    video = tmp_path / "trial.mp4"
    video.write_bytes(VIDEO.read_bytes())
    argv = ["run", str(video), "-c", str(SAMPLE), "--max-frames", "10", "--no-live"]
    assert main(argv) == 0
    out = tmp_path / "trial_spintrack"
    before = stamps(out)
    assert main(argv) == 0  # the same video: tracked before, nothing to do
    assert stamps(out) == before
    assert summary(out)["run"]["video"]["size"] == video.stat().st_size
    stat = video.stat()
    os.utime(video, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert main(argv) == 0  # another recording at that path: tracked again
    assert stamps(out) != before


def test_a_folder_another_run_holds_is_left_to_that_run(tmp_path, caplog):
    """Two copies of one batch split its videos; they do not track each twice."""
    out = tmp_path / "out"
    out.mkdir()
    marker = out / "run.lock"
    held = {"host": socket.gethostname(), "pid": os.getpid(), "inputs": "whatever"}
    marker.write_text(json.dumps(held))
    with caplog.at_level(logging.INFO, logger="spintrack"):
        assert run_sample(out) == 0
    assert not (out / "tracks.parquet").exists()
    assert any("being tracked by pid" in r.getMessage() for r in caplog.records)
    # `--force` takes it all the same: the pid may be another program's by now.
    marker.write_text(json.dumps({**held, "pid": os.getppid()}))
    assert run_sample(out, "--force") == 0
    assert (out / "tracks.parquet").exists() and not marker.exists()
    (out / "summary.json").unlink()
    # The folder of a run that is gone is taken over, and the marker released.
    marker.write_text(json.dumps({**held, "pid": 0}))
    assert run_sample(out) == 0
    assert (out / "tracks.parquet").exists() and not marker.exists()


def test_a_failing_video_leaves_the_others_to_run(tmp_path, monkeypatch, caplog):
    sound = tmp_path / "sound.wav"  # a file FFmpeg opens, without a video stream
    with wave.open(str(sound), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(8000)
        f.writeframes(bytes(1600))
    for name in ("broken.mp4", "good.mp4"):
        (tmp_path / name).symlink_to(VIDEO)
    open_source = spintrack.io.sources.open_source

    def open_or_break(spec):
        if Path(spec).name == "broken.mp4":
            raise RuntimeError("a bug")
        return open_source(spec)

    monkeypatch.setattr(spintrack.io.sources, "open_source", open_or_break)
    videos = [str(tmp_path / name) for name in ("sound.wav", "broken.mp4", "good.mp4")]
    argv = ["run", *videos, "-c", str(SAMPLE), "--max-frames", "10", "--no-live"]
    with caplog.at_level(logging.ERROR, logger="spintrack"):
        assert main(argv) == 1
    assert pl.read_parquet(tmp_path / "good_spintrack" / "tracks.parquet").height == 10
    errors = [r.getMessage() for r in caplog.records]
    assert "has no video stream" in errors[0]
    assert errors[1] == "error: RuntimeError: a bug" and caplog.records[1].exc_info
    assert errors[2].startswith("2 of 3 videos failed")


def test_two_videos_never_share_a_folder(tmp_path):
    """`output.name` names every video's folder the same: the second is refused."""
    config = tmp_path / "config.toml"
    config.write_text(SAMPLE.read_text() + '\n[output]\nname = "trial"\n')
    for name in ("a.mp4", "b.mp4"):
        (tmp_path / name).symlink_to(VIDEO)
    videos = [str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")]
    argv = ["run", *videos, "-c", str(config), "--max-frames", "10", "--no-live"]
    assert main([*argv, "--force"]) == 1
    source = summary(tmp_path / "trial_spintrack")["provenance"]["source"]
    assert Path(source).name == "a.mp4"


def test_a_video_cut_short_is_said_to_be(tmp_path, caplog):
    cut = tmp_path / "cut.mp4"  # the header lists 1050 frames, the data holds fewer
    cut.write_bytes(VIDEO.read_bytes()[:200_000])
    argv = ["run", str(cut), "-c", str(SAMPLE), "--no-live"]
    with caplog.at_level(logging.WARNING, logger="spintrack"):
        assert main(argv) == 0
    quality = summary(tmp_path / "cut_spintrack")["quality"]
    n = quality["n_frames"]
    assert 0 < n < 1050
    assert quality["checks"]["video"] == f"ended after {n} of the 1050 frames it lists"
    assert any("cut short" in r.getMessage() for r in caplog.records)


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no hangups on Windows")
def test_a_hangup_that_nohup_ignores_stays_ignored():
    def hang_up(args):
        os.kill(os.getpid(), signal.SIGHUP)
        time.sleep(0.1)  # where a handler would raise KeyboardInterrupt
        return 0

    previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        _invoke(hang_up, SimpleNamespace(verbose=False))  # Exit(130) if stopped
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, previous)
