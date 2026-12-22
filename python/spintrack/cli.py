"""The command line: `spintrack run`, `spintrack gui` and `spintrack doctor`.

Typer, and the modules a command needs, are imported here when it runs:
`import spintrack` loads neither.
"""

import contextlib
import json
import logging
import os
import signal
import socket
import sys
import time
from logging.handlers import MemoryHandler
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated
from urllib.parse import urlsplit

import typer
from typer.core import TyperGroup

from spintrack import __version__
from spintrack.config import (
    PATHS,
    Config,
    apply_overrides,
    check_address,
    is_override,
)

log = logging.getLogger("spintrack")

# The first lines of the config.toml a run writes.
RUN_CONFIG_HEADER = (
    "# The config this run used, with the command line's changes and what it found",
    "# in the recording. `spintrack run` on this file with `--out` another folder, and",
    "# the run's --two-pass and --max-frames if any, tracks the video the same way.",
)
# The file a run holds its folder with while it tracks, so that a second run of the
# same batch leaves that video to it (`_claim`).
RUN_MARKER = "run.lock"
# Every file a run can leave in its folder: its outputs, the temporary files they are
# written to first, and the marker.
RUN_FILES = (
    "tracks.parquet",
    "summary.json",
    "log.txt",
    "config.toml",
    "debug.mp4",
    "map.npz",
    "tracks.parquet.partial",
    "summary.json.partial",
    RUN_MARKER,
)
# Files only a run writes: their presence says the folder is a run's, not a user's.
SPINTRACK_FILES = (
    "tracks.parquet",
    "tracks.parquet.partial",
    "summary.json",
    "summary.json.partial",
    RUN_MARKER,
)
# How a run that did not finish ended (`RunStats.ended`); it is tracked again.
UNFINISHED = ("stopped", "interrupted", "failed")
# How long a second Ctrl-C waits for the first to write what was tracked.
CLOSING_S = 10.0
# What a positional argument ending so is taken for: a config, not a video.
CONFIG_SUFFIXES = (".toml", ".txt", ".yaml", ".yml")
STREAMING = "Streaming (FicTrac's line format)"
# Interfaces a page served on is reached from this machine only, through `ssh -L`
# from another.
LOOPBACK = ("127.0.0.1", "localhost", "::1")


class _Commands(TyperGroup):
    """The commands, with a hint for a video given without `run`."""

    def resolve_command(self, ctx, args):
        if args and self.get_command(ctx, args[0]) is None and _is_input(args[0]):
            ctx.fail(
                f"{args[0]!r} is not a command; to track it: spintrack run {args[0]}"
            )
        return super().resolve_command(ctx, args)


app = typer.Typer(
    cls=_Commands,
    help="Track the rotation of a trackball from video.",
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode="markdown",
    context_settings={"help_option_names": ["-h", "--help"]},
)

ConfigOption = Annotated[
    str | None,
    typer.Option(
        "-c",
        "--config",
        metavar="CONFIG",
        help="A config (`.toml`) to start from, such as one `spintrack gui` saved.",
    ),
]
SetOption = Annotated[
    list[str] | None,
    typer.Option(
        "--set",
        metavar="KEY=VALUE",
        help="Set a config key, such as `tracking.window_px=80` or "
        "`camera.position_deg=0,180,0`; `none` restores its default. Repeatable.",
    ),
]
HostOption = Annotated[
    str,
    typer.Option(
        "--host",
        metavar="HOST",
        help="The interface to serve the page on; by default, this machine.",
    ),
]
PortOption = Annotated[
    int | None,
    typer.Option(
        "--port",
        min=1,
        max=65535,
        metavar="PORT",
        show_default=False,
        help="The page's port (default: 8300). A busy port is passed over for the "
        "next free one.",
    ),
]
VerboseOption = Annotated[
    bool,
    typer.Option("-v", "--verbose", help="Debug messages, and a traceback on errors."),
]


def _version(value: bool) -> None:
    if value:
        typer.echo(f"spintrack {__version__}")
        raise typer.Exit


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Track the rotation of a trackball from video."""


def _jobs(args) -> list[tuple[str | None, str | None]]:
    """What to track, as (config, source) pairs.

    A positional argument is a config that names its video, or a video (or camera
    index), which `--config` then describes.

    A misuse is a usage error, through `args.ctx`: status 2, with the usage line.
    """
    for item in args.overrides:
        if not is_override(item):
            args.ctx.fail(f"--set takes KEY=VALUE, not {item!r}")
    try:  # a misspelled key or a wrong type, before any video is opened
        apply_overrides(Config(), args.overrides)
    except ValueError as exc:
        args.ctx.fail(str(exc))
    jobs: list[tuple[str | None, str | None]] = []
    for item in args.inputs:
        if is_override(item):
            args.ctx.fail(f"{item!r} sets a config key: --set {item}")
        if Path(item).suffix.lower() in CONFIG_SUFFIXES:
            if args.config:
                args.ctx.fail(
                    f"{item} is a config; --config goes with videos: spintrack "
                    f"{args.command} VIDEO --config CONFIG"
                )
            jobs.append((item, None))
        else:
            jobs.append((args.config, item))
    if not jobs:
        if not args.config:
            args.ctx.fail(f"name a video: spintrack {args.command} VIDEO")
        jobs.append((args.config, None))  # the config names its video
    if getattr(args, "out", None) and len(jobs) > 1:
        args.ctx.fail("--out names one video's folder; leave it out for several")
    return jobs


def _host_port(spec: str) -> tuple[str, int]:
    host, _, port = spec.rpartition(":")
    return host or "127.0.0.1", int(port)


def _address(value: str | None) -> str | None:
    """`--udp` and `--tcp`: HOST:PORT, or a usage error."""
    try:
        return None if value is None else check_address(value)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


def _serial_port(value: str | None) -> str | None:
    """`--serial`: PORT or PORT:BAUD, or a usage error."""
    if value is not None:
        port, colon, baud = value.partition(":")
        if not port or (colon and not baud.isdigit()):
            raise typer.BadParameter(f"{value!r} is not PORT or PORT:BAUD")
    return value


def _inputs(args, cfg) -> str:
    """A fingerprint of what a run is asked to do, to know it when asked again.

    It covers the config, before anything is found in the recording, and the options
    that change the outputs; not the streams, which change no file. Keys left at their
    defaults are left out, so that a key a later version adds changes nothing.
    """
    import hashlib

    data = cfg.model_dump(mode="json", exclude={"stream"}, exclude_defaults=True)
    # Paths are made absolute: the same config given from another folder, or by
    # another name, is the same run.
    for table, key in PATHS:
        owner = data.get(table) if table else data
        value = owner.get(key) if isinstance(owner, dict) else None
        if isinstance(value, str) and "://" not in value:
            owner[key] = os.path.abspath(value)
    data["options"] = {
        "two_pass": args.two_pass,
        "max_frames": args.max_frames,
        "save_map": args.save_map,
    }
    text = json.dumps(data, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def _outputs(
    args, cfg, src: str, inputs: str, folders: dict[Path, str]
) -> tuple[dict[str, Path], list[Path]] | None:
    """The files this run writes, by kind, and an earlier run's files it replaces.

    They go into one folder: `--out`, or NAME_spintrack next to the video (in the
    current directory for a camera or a URL), where NAME is `output.name` or the
    video's name.

    An earlier run there is replaced if it did not finish (interrupted, failed, killed
    or stopped from the page), or with `--force`. A finished run of the same `inputs`
    (`_inputs`) leaves nothing to do: None, and so does a folder another run holds.
    Any other finished run, a folder of files spintrack did not write, and any earlier
    run of a camera, is an error. `folders` holds the folders of the command's earlier
    videos, with their names, so that no two videos share one.
    """
    if args.out:
        folder = Path(args.out)
    else:
        if src.isdigit():
            place, name = Path(), "camera"
        elif "://" in src:
            place, name = Path(), Path(urlsplit(src).path).stem or "stream"
        else:
            place, name = Path(src).parent, Path(src).stem
        if cfg.output.name:
            name = Path(cfg.output.name).name
        folder = place / f"{name}_spintrack"
    key = folder.resolve()
    if key in folders:
        raise ValueError(
            f"{folder} is also the folder of {folders[key]} in this run; give each "
            f"video its own (the folder is named after output.name if set)"
        )
    folders[key] = src
    paths = {
        "tracks": folder / "tracks.parquet",
        "summary": folder / "summary.json",
        "log": folder / "log.txt",
        "config": folder / "config.toml",
    }
    if cfg.output.debug_video:
        paths["debug"] = folder / "debug.mp4"
    if args.save_map:
        paths["map"] = folder / "map.npz"
    # `_claim` holds the marker itself: it is never in the files this run deletes.
    earlier = [
        folder / name
        for name in RUN_FILES
        if name != RUN_MARKER and (folder / name).exists()
    ]
    held = _marker(folder)
    if args.force:
        return paths, earlier
    if held is not None and held.get("host") == socket.gethostname():
        if _alive(held.get("pid")):
            log.info(
                "%s is being tracked by pid %s (--force tracks it again)",
                folder, held.get("pid"),
            )  # fmt: skip
            return None
    elif held is not None:
        raise ValueError(
            f"{folder} is being tracked by {held.get('host')} (pid "
            f"{held.get('pid')}); --force tracks it again"
        )
    if not earlier and held is None:
        return paths, earlier
    what = "an earlier run"  # a camera's: it cannot be tracked again
    if not src.isdigit():
        run = _finished_run(folder)
        if run is None:
            if not _written_by_a_run(folder, earlier, held):
                raise ValueError(
                    f"files spintrack did not write in {folder}: {_names(earlier)} "
                    f"({_advice(args)})"
                )
            log.info("%s holds a run that did not finish, to be replaced", folder)
            return paths, earlier
        if run.get("inputs") == inputs:
            if _changed(run.get("video"), src):
                log.info("%s has changed since %s was written; tracking it again",
                         src, folder)  # fmt: skip
                return paths, earlier
            log.info("already tracked in %s (--force tracks again)", folder)
            return None
        what = "a finished run with other settings" if run else "a finished run"
    raise ValueError(
        f"outputs of {what} in {folder}: {_names(earlier)} ({_advice(args)})"
    )


def _names(earlier: list[Path]) -> str:
    """The files named in a refusal; a folder with none holds the marker alone."""
    return ", ".join(p.name for p in earlier) or RUN_MARKER


def _advice(args) -> str:
    """How to run the refused video again, without redoing a whole batch."""
    if getattr(args, "n_videos", 1) > 1:
        return "track that video alone with --force, or remove its folder"
    return "--force replaces them"


def _written_by_a_run(folder: Path, earlier: list[Path], held: dict | None) -> bool:
    """Whether the files in `folder` are an unfinished run's, not a user's own.

    An `--out` folder can be the user's own, holding a `config.toml`, a `log.txt` or a
    saved `map.npz` that no run wrote. Only a file a run alone writes, or a config
    with the header a run gives it, says the folder is a run's to replace.
    """
    if held is not None or any((folder / name).exists() for name in SPINTRACK_FILES):
        return True
    config = folder / "config.toml"
    if config in earlier:
        try:
            with config.open(encoding="utf-8") as handle:
                return handle.readline().rstrip("\n") == RUN_CONFIG_HEADER[0]
        except OSError, UnicodeDecodeError:  # unreadable: not a run's
            return False
    return False


def _marker(folder: Path) -> dict | None:
    """What `_claim` wrote in the folder's marker, if a run holds it."""
    try:
        held = json.loads((folder / RUN_MARKER).read_text(encoding="utf-8"))
    except OSError, ValueError:  # none, or cut short in writing
        return None
    return held if isinstance(held, dict) else {}


def _alive(pid) -> bool:
    """Whether a process of this host still has that pid.

    A pid of 0 or less names a process group, never a run: it is no live run.
    """
    if not isinstance(pid, int) or pid <= 0:
        return False
    if sys.platform == "win32":
        return _alive_on_windows(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # another user's
        return True
    return True


def _alive_on_windows(pid: int) -> bool:
    """`_alive` for Windows, where `os.kill(pid, 0)` sends Ctrl-C instead of asking."""
    import ctypes
    from ctypes import wintypes

    synchronize, access_denied, wait_timeout = 0x00100000, 5, 0x102
    # pyrefly: ignore[missing-attribute]
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel32.OpenProcess(synchronize, False, pid)
    if not handle:  # no such process, or another user's
        # pyrefly: ignore[missing-attribute]
        return ctypes.get_last_error() == access_denied
    try:  # a process that ended can keep its pid while a handle to it is open
        return kernel32.WaitForSingleObject(handle, 0) == wait_timeout
    finally:
        kernel32.CloseHandle(handle)


def _stamp(src: str) -> dict | None:
    """The video's size and modification time; None for a camera or a missing file."""
    if src.isdigit():
        return None
    try:
        stat = os.stat(src)
    except OSError:
        return None
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _changed(before, src: str) -> bool:
    """Whether the video is not the one a run of the same settings tracked.

    A video copied or exported again under the same name is tracked again: its path
    alone does not say it is the same recording.
    """
    now = _stamp(src)
    return isinstance(before, dict) and now is not None and before != now


def _finished_run(folder: Path) -> dict | None:
    """The `run` record of the finished run in `folder`; None if it did not finish.

    A run writes `summary.json` last, and says there how it ended (`UNFINISHED`); one
    that was killed, or tracked no frame, has none. An older spintrack's summary has no
    record: `{}`, a finished run of unknown inputs, and then the summary must also
    count the frames the parquet holds, as an interrupted run's would not.
    """
    tracks = folder / "tracks.parquet"
    if not tracks.exists():
        return None
    try:
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    except OSError, ValueError:  # none, or cut short in writing
        return None
    if not isinstance(summary, dict):
        return None
    run = summary.get("run", {})
    if not isinstance(run, dict):
        return None
    if run.get("ended") in UNFINISHED:
        return None
    if not run and not _counts_match(summary, tracks):
        return None
    return run


def _counts_match(summary: dict, tracks: Path) -> bool:
    """Whether the summary counts the frames `tracks.parquet` holds.

    A `--force` run of an older spintrack overwrote files in place: interrupted, it
    left the earlier run's `summary.json` beside its own partial `tracks.parquet`.
    Only the header of the parquet is read.
    """
    import polars as pl

    quality = summary.get("quality")
    if not isinstance(quality, dict) or "n_frames" not in quality:
        return False
    try:
        rows = pl.scan_parquet(tracks).select(pl.len()).collect().item()
    except OSError, pl.exceptions.PolarsError:  # not a parquet, or cut short
        return False
    return rows == quality["n_frames"]


def _streams(args, cfg) -> list:
    """The sockets, serial port and terminal the records are streamed to."""
    from spintrack.io.recorders import (
        Recorder,
        SerialRecorder,
        TcpRecorder,
        TerminalRecorder,
        UdpRecorder,
    )

    out: list[Recorder] = []
    stream = cfg.stream
    if args.udp or (stream.udp and not args.tcp):
        out.append(UdpRecorder(*_host_port(args.udp or stream.udp)))
    if args.tcp:
        out.append(TcpRecorder(*_host_port(args.tcp)))
    if args.serial or stream.serial:
        port, _, baud = (args.serial or stream.serial).partition(":")
        out.append(SerialRecorder(port, int(baud) if baud else 115200))
    if args.print:
        out.append(TerminalRecorder())
    return out


def _provenance(config, overrides, cfg, src: str, prepared) -> tuple[dict, dict]:
    """What the sidecar records about the inputs, and the summary lines they add."""
    camera = cfg.camera
    identity = camera.rotation is not None and not any(camera.rotation)
    given = {item.partition("=")[0] for item in overrides}

    def origin(*keys: str) -> str:
        return "command line" if given & set(keys) else "config"

    position = origin("camera.position_deg", "camera.rotation")
    checks = {"camera position": "identity (explicit)"} if identity else {}
    if prepared is not None and prepared.camera is not None:
        position = prepared.camera_position
        checks["camera position"] = prepared.camera.line()
    provenance = {
        "config": config,
        "overrides": list(overrides),
        "source": src,
        "vfov": {"value": camera.vfov_deg, "source": origin("camera.vfov_deg")},
        "ball": {"source": origin("ball.rim")},
        "camera_position": {
            "source": position,
            "position_deg": camera.position_deg,
            "identity": identity,
        },
    }
    if prepared is not None and prepared.camera is not None:
        provenance["camera_position"]["fit"] = prepared.camera.report()
    if prepared is not None:
        provenance["ball"] = prepared.report()
        checks["ball"] = prepared.line()
        if prepared.vfov is not None:
            provenance["vfov"] = prepared.vfov.report()
            checks["vfov"] = prepared.vfov.line()
    return provenance, checks


def _clock(seconds: float) -> str:
    minutes, s = divmod(round(seconds), 60)
    hours, m = divmod(minutes, 60)
    return f"{hours}:{m:02d}:{s:02d}" if hours else f"{m}:{s:02d}"


def _progress(stats) -> None:
    done = f"{stats.frames} frames"
    if stats.total and stats.fps > 0:
        left = max(stats.total - stats.frames, 0) / stats.fps
        done = (
            f"{100 * stats.frames / stats.total:.0f}% ({stats.frames}/{stats.total} "
            f"frames, {_clock(left)} left)"
        )
    log.info("%s, %d dropped, %.0f fps", done, stats.dropped, stats.fps)


class _RunLog:
    """A run's log.txt: the lines the terminal shows at INFO, and warnings.

    Attached for the whole run: lines logged before the output folder exists are held
    back and written once `open` names the file (a run refused before that leaves no
    files), and the error that ends a run is in it too.
    """

    def __init__(self):
        # With no target it keeps every record; with one, it writes each through.
        self._buffer = MemoryHandler(1, flushLevel=logging.NOTSET)
        self._buffer.setLevel(logging.INFO)
        self._loggers = (log, logging.getLogger("py.warnings"))
        for logger in self._loggers:
            logger.addHandler(self._buffer)

    def open(self, path: Path) -> None:
        target = logging.FileHandler(path, "w", encoding="utf-8")
        target.setFormatter(logging.Formatter("%(message)s"))
        self._buffer.setTarget(target)
        self._buffer.flush()

    def close(self) -> None:
        for logger in self._loggers:
            logger.removeHandler(self._buffer)
        target = self._buffer.target
        self._buffer.close()
        if target is not None:
            target.close()


def _start_page(args, mode: str, controls=None):
    """The page's live view, serving at `view.url`; None when no port could be had."""
    from spintrack.web.live import LiveView
    from spintrack.web.server import serve

    name = "live view" if mode == "run" else "gui"
    view = LiveView(mode)
    try:
        view.url, view.stop_server = serve(
            view, controls, port=args.port, host=args.host
        )
    except OSError as exc:
        log.warning("%s: off (%s)", name, exc)
        view.close()
        return None
    port = int(view.url.split("/")[2].rsplit(":", 1)[1])
    if args.port and port != args.port:
        log.info("port %d is busy; serving on %d", args.port, port)
    if args.host in LOOPBACK:
        log.info(
            "%s: %s (from another machine: ssh -L %d:localhost:%d %s)",
            name, view.url, port, port, socket.gethostname(),
        )  # fmt: skip
    else:
        log.info("%s: %s", name, view.url)
    return view


def _run(args) -> int:
    import cv2

    # OpenCV spreads its remaps and filters over every core by default; two threads
    # track as fast and leave the rest of the machine to other runs.
    cv2.setNumThreads(2)
    jobs = _jobs(args)
    args.n_videos = len(jobs)  # how a refused folder is best run again (`_advice`)
    overrides = args.overrides
    view = None if args.no_live or args.dry_run else _start_page(args, "run")
    ends: list[str] = []
    folders: dict[Path, str] = {}  # the folders written so far, for `_outputs`
    try:
        for i, (config, src) in enumerate(jobs):
            if len(jobs) > 1:
                log.info("[%d/%d] %s", i + 1, len(jobs), src or config)
            if view is not None:
                view.video(src or config, i, len(jobs))
            ends.append(_run_job(args, config, src, overrides, view, folders))
            if view is not None and view.stop_requested:
                break
    finally:
        if view is not None:
            view.close()
    if view is not None and view.stop_requested:
        # The page's Stop ends the command as Ctrl-C does.
        left = len(jobs) - len(ends)
        untracked = f"; {left} of {len(jobs)} videos not tracked" if left else ""
        log.error("stopped%s", untracked)
        return 130
    failed, skipped = ends.count("failed"), ends.count("skipped")
    if len(jobs) > 1 and not args.dry_run:
        done = f"{len(ends) - failed - skipped} tracked, {skipped} tracked before"
        if failed:
            log.error("%d of %d videos failed (%s)", failed, len(jobs), done)
        else:
            log.info("%d videos: %s", len(jobs), done)
    return 1 if failed else 0


def _run_job(args, config, src, overrides, view, folders=None) -> str:
    """Track one video into its folder: how it ended, as `_track_job` says.

    A failure is logged and is "failed", whatever raised it, so that the videos after
    it still run; an error spintrack did not foresee comes with its traceback.
    `folders` holds the folders of the command's earlier videos; a lone video (the
    page of `spintrack gui`) needs none.
    """
    from spintrack.detect import DetectionError

    run_log = _RunLog()
    try:
        if folders is None:
            folders = {}
        return _track_job(args, config, src, overrides, view, run_log, folders)
    except (OSError, ValueError, DetectionError) as exc:
        message = _message(exc)
        log.error("error: %s", message, exc_info=args.verbose)
    except KeyboardInterrupt:
        log.error("interrupted")
        raise
    except Exception as exc:  # a bug, or a library's own error
        message = f"{type(exc).__name__}: {exc}"
        log.exception("error: %s", message)
    finally:
        run_log.close()
    if view is not None:
        view.finish("failed", message)
    return "failed"


def _track_job(args, config, src, overrides, view, run_log, folders) -> str:
    """Track one video into its folder (`_outputs`); how it ended.

    "done", "stopped" from the page, or "skipped": the folder holds a finished run of
    the same inputs, or the run is a dry run.
    """
    from spintrack.autofit import check_config, complete_config
    from spintrack.io.parquet import ParquetWriter
    from spintrack.io.sources import open_source
    from spintrack.pipeline import RunStats, close_all, open_config, run
    from spintrack.quality import format_summary, write_sidecar

    cfg, src = open_config(config, src, overrides, args.two_pass)
    if view is not None:
        view.rename(src)
    if args.debug_video:
        cfg.output.debug_video = True
    inputs = _inputs(args, cfg)
    planned = _outputs(args, cfg, src, inputs, folders)
    if planned is None:
        if view is not None:
            view.finish("skipped", "tracked before")
        return "skipped"
    outputs, earlier = planned
    folder = outputs["tracks"].parent
    if args.dry_run:
        # What the real run fails at before its slow work fails here too.
        if not src.isdigit():  # the video opens; a camera is left alone
            open_source(src).close()
        check_config(cfg)
        _check_writable(folder)
        replaced = f", replacing {len(earlier)} files" if earlier else ""
        log.info("would track %s into %s%s", src, folder, replaced)
        return "skipped"
    source = open_source(src)
    recorders = []
    made = claimed = False
    stats = RunStats()
    started = time.perf_counter()
    summary = None

    def write_summary() -> None:
        # Also of a run that was interrupted or failed, for the frames it tracked. It
        # is written last: this record is what marks a finished run. `video` tells a
        # video replaced at the same path from the one tracked here.
        nonlocal summary
        if stats.quality is None or not outputs["tracks"].exists():
            return
        elapsed = time.perf_counter() - started
        log.info(
            "%s: %d frames, %d dropped, %.1f s (%.0f fps)",
            stats.ended if stats.ended in UNFINISHED else "done",
            stats.frames, stats.dropped, elapsed, stats.frames / max(elapsed, 1e-9),
        )  # fmt: skip
        log.debug("tracking: %.2f ms/frame", stats.tracking_ms_per_frame)
        stats.quality.checks = {**checks, **stats.quality.checks}
        summary = format_summary(stats.quality)
        log.info("%s", summary)
        sidecar = {**provenance, "geometry": stats.geometry}
        record = {"ended": stats.ended, "inputs": inputs, "video": _stamp(src)}
        write_sidecar(outputs["summary"], stats.quality, sidecar, run=record)
        written = ", ".join(p.name for p in outputs.values() if p.exists())
        log.info("wrote %s in %s", written, folder)

    try:
        # What can fail at once does, before the slow search for what the config
        # leaves open: a folder that cannot be written, a stream that cannot connect.
        try:
            made = _claim(folder, inputs, src, args.force)
        except _Held as exc:
            log.info("%s", exc)
            if view is not None:
                view.finish("skipped", "tracked by another run")
            return "skipped"
        claimed = True
        recorders = _streams(args, cfg)
        if view is not None:
            view.status("finding what the config leaves open")
        prepared = complete_config(cfg, src)
        provenance, checks = _provenance(config, overrides, cfg, src, prepared)
        # An earlier run's files go only now, so that a run that fails before this
        # point leaves them be; a file this run reads is never one of them.
        reads = _reads(cfg, config)
        for path in earlier:
            if path.resolve() not in reads:
                path.unlink(missing_ok=True)
        run_log.open(outputs["log"])
        cfg.save(outputs["config"], RUN_CONFIG_HEADER, full=True)
        recorders.append(ParquetWriter(outputs["tracks"], provenance))
        size = f"{source.width}x{source.height}, {source.fps:g} fps"
        n = getattr(source, "n_frames", None)
        log.info(
            "spintrack %s: %s (%s%s)",
            __version__, src, size, f", {n} frames" if n else "",
        )  # fmt: skip
        started = time.perf_counter()
        run(
            cfg,
            source,
            recorders,
            two_pass_source=(lambda: open_source(src)) if args.two_pass else None,
            max_frames=args.max_frames,
            progress=_progress,
            debug_video=outputs.get("debug"),
            save_map=outputs.get("map"),
            view=view,
            masks=prepared.masks() if prepared is not None else (),
            stats=stats,
        )
    finally:
        try:
            close_all(source.close, *(r.close for r in recorders), write_summary)
        finally:
            if claimed:
                _release(folder)
            if made:
                _drop_if_empty(folder)
    if stats.frames == 0 and stats.ended != "stopped":
        raise OSError(f"{src}: no frame could be read")
    ended = "stopped" if stats.ended == "stopped" else "done"
    if view is not None:
        view.finish(ended, summary)
    return ended


class _Held(Exception):
    """Another run of this host holds the folder, and is tracking that video."""


def _claim(folder: Path, inputs: str, src: str, force: bool) -> bool:
    """Make the run's folder, check it can be written, and hold it with the marker.

    The marker (`RUN_MARKER`) is made with `O_EXCL`, so that two copies of one batch
    split the videos between them instead of tracking each twice: a folder another
    live run of this host holds raises `_Held`. `_outputs` has already allowed a
    marker of a run that is gone to be taken over, and `force` takes over any: a pid
    that another program has since got looks like a live run. Returns whether the
    folder was made here.
    """
    import tempfile

    made = not folder.exists()
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryFile(dir=folder):
            pass
    except OSError as exc:
        if made:
            _drop_if_empty(folder)
        raise OSError(f"{folder}: cannot write there ({exc.strerror})") from exc
    record = {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "inputs": inputs,
        "video": src,
    }
    marker = folder / RUN_MARKER
    for attempt in (1, 2):
        try:
            fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            held = _marker(folder) or {}
            live = held.get("host") == socket.gethostname() and _alive(held.get("pid"))
            if attempt == 2 or (live and not force):
                raise _Held(
                    f"{folder} is being tracked by pid {held.get('pid')}; left to it"
                ) from None
            marker.unlink(missing_ok=True)  # a run that is gone, or another host
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        break
    return made


def _release(folder: Path) -> None:
    """Remove the folder's marker, unless a `--force` run has put its own there."""
    held = _marker(folder) or {}
    if (held.get("host"), held.get("pid")) == (socket.gethostname(), os.getpid()):
        (folder / RUN_MARKER).unlink(missing_ok=True)


def _reads(cfg, config: str | None) -> set[Path]:
    """The files the run reads, which it must not delete as an earlier run's.

    `tracking.initial_map` and `tracking.initial_illumination` can name a map an
    earlier run of the same folder saved, and the config itself can be in it.
    """
    paths = set()
    for table, key in PATHS:
        if table is None:
            continue
        value = getattr(getattr(cfg, table), key, None)
        if isinstance(value, str):
            paths.add(Path(value).resolve())
    if config is not None:
        paths.add(Path(config).resolve())
    return paths


def _check_writable(folder: Path) -> None:
    """Raise if a run could not write in `folder` (`--dry-run`, before it exists)."""
    existing = folder.resolve()
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    if not os.access(existing, os.W_OK | os.X_OK):
        raise OSError(f"{folder}: cannot write there (Permission denied)")


def _drop_if_empty(folder: Path) -> None:
    """Remove `folder` if a run left nothing in it."""
    try:
        if not any(folder.iterdir()):
            folder.rmdir()
    except OSError:
        pass


def _gui(args) -> int:
    from spintrack.web.gui import GuiSession

    ((config, src),) = _jobs(args)
    overrides = args.overrides
    # Where Save writes: the config the gui started from, or one next to the video.
    if config is not None:
        save_to = Path(config)
    else:
        assert src is not None  # without a config, a job names its video
        save_to = (Path(src).parent if not src.isdigit() else Path()) / "spintrack.toml"
    session = GuiSession(config, src, overrides, save_to)
    view = _start_page(args, "gui", session)
    if view is None:
        return 1
    try:
        if not args.no_browser and _graphical() and view.url:
            import webbrowser

            webbrowser.open(view.url)
        session.serve(view)  # until Ctrl-C or the page's Quit
    finally:
        session.close()
        view.close()
    return 0


def _graphical() -> bool:
    """Whether a browser opened here would show up on a screen."""
    import os

    if sys.platform in ("darwin", "win32"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _message(exc: BaseException) -> str:
    if isinstance(exc, OSError) and exc.filename and exc.strerror:
        return f"{exc.filename}: {exc.strerror}"
    return str(exc)


def _is_input(arg: str) -> bool:
    """Whether a first argument is a `run` input: a path, a camera index or KEY=VALUE.

    A path counts even if missing, but a bare word must name a file, so that a
    misspelled command still gets Click's suggestion of the command meant.
    """
    path = Path(arg)
    return (
        bool(path.suffix)
        or path.name != arg
        or arg.isdigit()
        or is_override(arg)
        or path.is_file()
    )


def _interrupter():
    """A signal handler that stops the command once, and lets it close what it holds.

    A second Ctrl-C would break into the closing and lose the records and the summary.
    For `CLOSING_S` seconds it is only answered; after that it stops a closing that is
    stuck, on a camera that no longer answers for one.
    """
    first = None

    def handler(signum, frame):
        nonlocal first
        now = time.monotonic()
        if first is not None and now - first < CLOSING_S:
            # Not logged: the signal can land in the middle of a write to stderr, and a
            # second one from here would raise.
            with contextlib.suppress(OSError):
                os.write(2, b"stopping: writing what was tracked\n")
            return
        first = now
        # polars hooks Ctrl-C when imported, and raises it from the write of the records
        # whatever this handler does: installed again, the handler has it to itself.
        for s in signal.valid_signals():
            if signal.getsignal(s) is handler:
                signal.signal(s, handler)
        raise KeyboardInterrupt

    return handler


def _invoke(command, args) -> None:
    """Run a command's body with logging and signals set up, and exit with its status.

    An error the user can act on (a missing file, a wrong config key) is one line, with
    the traceback under `--verbose`; status 1. Ctrl-C, a kill or a hangup stops the
    command as Ctrl-C does; status 130. A signal ignored when the command starts stays
    ignored: under `nohup`, closing the terminal does not stop it.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.captureWarnings(True)
    log.setLevel(logging.DEBUG if args.verbose else logging.INFO)
    from spintrack.detect import DetectionError

    # A kill, or the hangup of a closed terminal, stops a run as Ctrl-C does, so the
    # records so far are still written.
    names = ("SIGINT", "SIGTERM", "SIGHUP")
    kills = [getattr(signal, n) for n in names if hasattr(signal, n)]
    interrupt = _interrupter()
    handlers = {
        s: signal.signal(s, interrupt)
        for s in kills
        if signal.getsignal(s) != signal.SIG_IGN
    }
    try:
        status = command(args)
    except KeyboardInterrupt:
        status = 130
    except (OSError, ValueError, DetectionError) as exc:
        log.error("error: %s", _message(exc), exc_info=args.verbose)
        status = 1
    finally:
        for s, handler in handlers.items():
            signal.signal(s, handler)
    if status:
        raise typer.Exit(status)


@app.command()
def run(
    ctx: typer.Context,
    videos: Annotated[
        list[str] | None,
        typer.Argument(
            show_default=False,
            help="Videos or camera indices, or configs (`.toml`) that name their "
            "video.",
        ),
    ] = None,
    config: ConfigOption = None,
    set_: SetOption = None,
    out: Annotated[
        str | None,
        typer.Option(
            "-o",
            "--out",
            metavar="DIR",
            help="The output folder, for one video (default: `NAME_spintrack` next "
            "to it).",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Track again a video an earlier run finished, replacing its outputs.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Say what each video's run would do, and check its config and video, "
            "without tracking.",
        ),
    ] = False,
    two_pass: Annotated[
        bool,
        typer.Option(
            "--two-pass",
            help="Map the ball in a first pass, then re-track from that map.",
        ),
    ] = False,
    max_frames: Annotated[
        int | None, typer.Option(min=1, metavar="N", help="Stop after N frames.")
    ] = None,
    debug_video: Annotated[
        bool,
        typer.Option(
            "--debug-video",
            help="Also write an annotated video, `debug.mp4` "
            "(`--set output.debug_video=true`).",
        ),
    ] = False,
    save_map: Annotated[
        bool, typer.Option("--save-map", help="Also write the final map, `map.npz`.")
    ] = False,
    no_live: Annotated[
        bool,
        typer.Option(
            "--no-live", help="Serve no live view (by default its link is printed)."
        ),
    ] = False,
    host: HostOption = "127.0.0.1",
    port: PortOption = None,
    udp: Annotated[
        str | None,
        typer.Option(
            metavar="HOST:PORT",
            callback=_address,
            help="Stream records over UDP.",
            rich_help_panel=STREAMING,
        ),
    ] = None,
    tcp: Annotated[
        str | None,
        typer.Option(
            metavar="HOST:PORT",
            callback=_address,
            help="Stream records over TCP.",
            rich_help_panel=STREAMING,
        ),
    ] = None,
    serial: Annotated[
        str | None,
        typer.Option(
            metavar="PORT[:BAUD]",
            callback=_serial_port,
            help="Stream records over a serial port (the `serial` extra).",
            rich_help_panel=STREAMING,
        ),
    ] = None,
    print_: Annotated[
        bool,
        typer.Option(
            "--print",
            help="Print records to the terminal.",
            rich_help_panel=STREAMING,
        ),
    ] = False,
    verbose: VerboseOption = False,
) -> None:
    """Track the ball in each video.

    The ball, the field of view and the camera position come from the config (`-c`)
    when it has them, and from the recording when not. `--set` changes the config's
    keys for this run.

    Each video gets a folder, `NAME_spintrack` next to it (or `--out`), with
    `tracks.parquet`, `summary.json`, `log.txt` and `config.toml`, the config as run.
    The live view, whose link is printed first, shows the run as it goes.

    Running the same command again skips the videos it finished and tracks again
    those it did not (interrupted, failed or stopped). A video an earlier run finished
    with other settings is refused unless `--force`. One that fails leaves the others
    to run, and the exit status is 1.
    """
    args = SimpleNamespace(
        ctx=ctx,
        command="run",
        inputs=videos or [],
        config=config,
        overrides=set_ or [],
        out=out,
        force=force,
        dry_run=dry_run,
        two_pass=two_pass,
        max_frames=max_frames,
        debug_video=debug_video,
        save_map=save_map,
        no_live=no_live,
        host=host,
        port=port,
        udp=udp,
        tcp=tcp,
        serial=serial,
        print=print_,
        verbose=verbose,
    )
    _invoke(_run, args)


@app.command()
def gui(
    ctx: typer.Context,
    video: Annotated[
        str | None,
        typer.Argument(
            show_default=False,
            help="The video or camera index, or a config (`.toml`) that names its "
            "video.",
        ),
    ] = None,
    config: ConfigOption = None,
    set_: SetOption = None,
    host: HostOption = "127.0.0.1",
    port: PortOption = None,
    no_browser: Annotated[
        bool,
        typer.Option(
            "--no-browser", help="Print the page's link without opening a browser."
        ),
    ] = False,
    verbose: VerboseOption = False,
) -> None:
    """Fix a video's config while it tracks.

    Opens a page that tracks the video live while you fix the ball, the camera
    position and the tracking parameters, and saves them as a config for
    `spintrack run -c CONFIG`.
    """
    args = SimpleNamespace(
        ctx=ctx,
        command="gui",
        inputs=[video] if video is not None else [],
        config=config,
        overrides=set_ or [],
        host=host,
        port=port,
        no_browser=no_browser,
        verbose=verbose,
    )
    _invoke(_gui, args)


# Each status's marker and color, as `octacam doctor` shows them.
MARKERS = {
    "ok": ("\N{CHECK MARK}", "green"),
    "warn": ("\N{WARNING SIGN}", "yellow"),
    "error": ("\N{BALLOT X}", "red"),
    "info": ("\N{BULLET}", "cyan"),
}


@app.command()
def doctor(
    json_output: Annotated[
        bool,
        typer.Option(
            "--json", help="Print the report as JSON, for scripts, instead of text."
        ),
    ] = False,
    check: Annotated[
        bool,
        typer.Option(
            "--check", help="Exit with status 1 on warnings too, not only on errors."
        ),
    ] = False,
    verbose: VerboseOption = False,
) -> None:
    """Report what this installation can do.

    Checks Python, the compiled core, PyTorch and the device SAM 3 runs on, whether
    SAM 3's checkpoint is cached, PyAV's FFmpeg and the serial extra. It downloads
    nothing. Exits with status 1 on errors (and on warnings with `--check`).
    """
    args = SimpleNamespace(json=json_output, check=check, verbose=verbose)
    _invoke(_doctor, args)


def _doctor(args) -> int:
    from spintrack.doctor import report

    sections = report()
    statuses = [status for s in sections for status, _ in s.findings]
    errors, warnings = statuses.count("error"), statuses.count("warn")
    if args.json:
        payload = {
            "spintrack_version": __version__,
            "sections": [
                {
                    "title": s.title,
                    "findings": [{"status": st, "text": t} for st, t in s.findings],
                }
                for s in sections
            ],
        }
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(f"spintrack doctor -- spintrack {__version__}")
        for s in sections:
            typer.echo(f"\n{s.title}")
            for status, text in s.findings:
                marker, color = MARKERS[status]
                typer.echo("  " + typer.style(marker, fg=color) + f" {text}")
        typer.echo()
        if errors or warnings:
            typer.echo(f"{errors} error(s), {warnings} warning(s).")
        else:
            typer.secho("All checks passed.", fg="green", bold=True)
    return int(bool(errors or (args.check and warnings)))


def main(argv: list[str] | None = None) -> int:
    """Run the command line on `argv` (by default `sys.argv[1:]`); the exit status."""
    try:
        app(args=argv, prog_name="spintrack")
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else int(exc.code is not None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
