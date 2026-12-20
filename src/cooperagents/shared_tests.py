"""Asynchronous, attempt-local publication of bounded test snapshots."""

from __future__ import annotations

import errno
import json
import os
import shutil
import stat
import sys
import tempfile
import threading
import time
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

from cooperagents.channel_runtime import ChannelEvents, ChannelInfrastructureError
from cooperagents.channels import (
    SHARED_TEST_MAX_FILE_BYTES,
    SHARED_TEST_MAX_FILES,
    SHARED_TEST_MAX_PATH_BYTES,
    SHARED_TEST_MAX_SNAPSHOT_BYTES,
    Channel,
    ChannelEvent,
    SharedTestFile,
)
from cooperagents.channels import (
    ChannelEventKind as Kind,
)
from cooperagents.channels import (
    ChannelEventReason as Reason,
)

_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_EVIDENCE_DIRECTORY = "shared-test-evidence-v1"


def _evidence_key(attempt_id: str) -> str:
    return sha256(attempt_id.encode("ascii")).hexdigest()


def _check_private(descriptor: int, mode: int) -> os.stat_result:
    info = os.fstat(descriptor)
    if stat.S_IMODE(info.st_mode) != mode or info.st_uid != os.geteuid():
        raise ValueError("Shared-test evidence has unsafe ownership or permissions")
    return info


def read_shared_test_evidence(journal_path: Path, event: ChannelEvent) -> bytes:
    """Read verified private bytes referenced by a trusted journal's channel event."""
    if event.channel is not Channel.SHARED_TESTS or event.file is None:
        raise ValueError("Expected a shared-test event with published file metadata")
    root = os.open(journal_path.resolve().parent / _EVIDENCE_DIRECTORY, _DIRECTORY)
    try:
        _check_private(root, 0o700)
        attempt = os.open(_evidence_key(event.attempt_id), _DIRECTORY, dir_fd=root)
        try:
            _check_private(attempt, 0o700)
            descriptor = os.open(event.file.content_sha256, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=attempt)
            with os.fdopen(descriptor, "rb") as source:
                info = _check_private(source.fileno(), 0o600)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != event.file.size_bytes:
                    raise ValueError("Invalid shared-test evidence file")
                data = source.read(SHARED_TEST_MAX_FILE_BYTES + 1)
        finally:
            os.close(attempt)
    finally:
        os.close(root)
    if len(data) != event.file.size_bytes or sha256(data).hexdigest() != event.file.content_sha256:
        raise ValueError("Shared-test evidence does not match its journal digest")
    return data


class _Unstable(Exception):
    pass


class _OverLimit(Exception):
    def __init__(self, reason: Reason) -> None:
        self.reason = reason


def _identity(info: os.stat_result) -> tuple:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _valid_path(path: str) -> bool:
    return not any(unicodedata.category(char) in {"Cc", "Cf", "Cs"} for char in path) and len(path.encode()) <= SHARED_TEST_MAX_PATH_BYTES


def _read_file(directory: int, name: str, expected: os.stat_result) -> bytes:
    if hasattr(os, "O_PATH"):
        # Pin the inode and verify it before opening for I/O, even if a worker
        # swaps a regular file with a device between stat and open.
        pinned = os.open(name, os.O_PATH | os.O_NOFOLLOW, dir_fd=directory)
        try:
            if _identity(os.fstat(pinned)) != _identity(expected):
                raise _Unstable
            descriptor = os.open(f"/proc/self/fd/{pinned}", os.O_RDONLY | os.O_NONBLOCK)
        finally:
            os.close(pinned)
    else:
        # Portable scanner for offline tests. The production adapter is Linux.
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(descriptor, "rb") as file:
        if _identity(os.fstat(file.fileno())) != _identity(expected):
            raise _Unstable
        data = file.read(SHARED_TEST_MAX_FILE_BYTES + 1)
        if len(data) != expected.st_size or _identity(os.fstat(file.fileno())) != _identity(expected):
            raise _Unstable
    if _identity(os.stat(name, dir_fd=directory, follow_symlinks=False)) != _identity(expected):
        raise _Unstable
    return data


def _scan(root: Path, deadline: float) -> tuple[dict[str, bytes], set[Reason], dict[str, tuple]]:
    files: dict[str, bytes] = {}
    rejected: set[Reason] = set()
    identities: dict[str, tuple] = {}
    total = 0
    entries = 0

    def visit(directory: int, parent: str) -> None:
        nonlocal total, entries
        before = _identity(os.fstat(directory))
        with os.scandir(directory) as children:
            for entry in children:
                if time.monotonic() > deadline:
                    raise _Unstable
                name = entry.name
                path = f"{parent}/{name}" if parent else name
                if not _valid_path(path):
                    rejected.add(Reason.INVALID_PATH)
                    continue
                info = os.stat(name, dir_fd=directory, follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    child = os.open(name, _DIRECTORY, dir_fd=directory)
                    try:
                        if _identity(os.fstat(child)) != _identity(info):
                            raise _Unstable
                        visit(child, path)
                    finally:
                        os.close(child)
                    continue
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    rejected.add(Reason.INVALID_FILE_TYPE)
                    continue
                if info.st_size > SHARED_TEST_MAX_FILE_BYTES:
                    rejected.add(Reason.FILE_TOO_LARGE)
                    continue
                entries += 1
                if entries > SHARED_TEST_MAX_FILES:
                    raise _OverLimit(Reason.TOO_MANY_FILES)
                total += info.st_size
                if total > SHARED_TEST_MAX_SNAPSHOT_BYTES:
                    raise _OverLimit(Reason.SNAPSHOT_TOO_LARGE)
                files[path] = _read_file(directory, name, info)
                identities[path] = _identity(info)
        if _identity(os.fstat(directory)) != before:
            raise _Unstable

    descriptor = os.open(root, _DIRECTORY)
    try:
        visit(descriptor, "")
    finally:
        os.close(descriptor)
    return files, rejected, identities


@dataclass(eq=False)
class _Snapshot:
    directory: Path
    files: dict[str, SharedTestFile] = field(default_factory=dict)
    revision: int = 0
    readers: int = 0


@dataclass
class _Author:
    own: Path
    snapshot: _Snapshot
    epoch: int = 0
    busy: bool = False
    finished: bool = False
    step: int = 0
    rejected: set[Reason] = field(default_factory=set)
    warnings: set[Reason] = field(default_factory=set)


class SharedTests:
    """Own the publisher and immutable snapshots for exactly two workers."""

    def __init__(self, events: ChannelEvents, scratch: Path) -> None:
        self._events = events
        scratch = scratch.resolve()
        self.evidence_root = scratch / _EVIDENCE_DIRECTORY / _evidence_key(events.attempt_id)
        self._retained: set[str] = set()
        self._temp = tempfile.TemporaryDirectory(prefix="ca-tests-", dir=scratch)
        self.root = Path(self._temp.name)
        self._authors: dict[str, _Author] = {}
        self._condition = threading.Condition()
        self._requested: dict[str, int] = {}
        self._pending: dict[str, dict[str, tuple[Kind, SharedTestFile, str, int]]] = {}
        self._retired: list[_Snapshot] = []
        self._closing = False
        self._error: Exception | None = None
        self.mount_root = self.root / "mount"
        try:
            self.mount_root.mkdir()
            for worker in events.peers:
                (self.mount_root / worker).mkdir()
                own = self.root / f"own-{worker}"
                own.mkdir(mode=0o700)
                empty = self.root / f"empty-{worker}"
                empty.mkdir()
                self._authors[worker] = _Author(own, _Snapshot(empty))
                self._pending[worker] = {}
            self._thread = threading.Thread(target=self._publish_loop, name="shared-test-publisher")
            self._thread.start()
        except BaseException:
            self._temp.cleanup()
            raise

    def __enter__(self) -> SharedTests:
        return self

    def __exit__(self, exc_type, error, traceback) -> None:
        try:
            self.close()
        except Exception:
            if error is None:
                raise
            error.add_note("Shared-test publisher cleanup also failed")

    @contextmanager
    def mounts(self, worker: str):
        """Pin a single peer revision for the duration of a sandbox command."""
        with self._condition:
            self.check()
            peer = self._events.peers[worker]
            snapshot = self._authors[peer].snapshot
            snapshot.readers += 1
        try:
            yield self._authors[worker].own, snapshot.directory, snapshot.files
        finally:
            with self._condition:
                snapshot.readers -= 1

    def execute(self, env, worker: str, command: str, *, timeout: int, observe=None):
        with self.mounts(worker) as (own, snapshot, files):
            if observe is not None:
                observe(files)
            try:
                return env.execute_shared_tests(
                    command, mount_root=self.mount_root, worker=worker, peer=self._events.peers[worker],
                    own=own, snapshot=snapshot, timeout=timeout,
                )
            except Exception as exc:
                self._events.emit(worker, Channel.SHARED_TESTS, Kind.TRANSPORT_ERROR)
                raise ChannelInfrastructureError("Shared-test sandbox execution failed") from exc

    def prepare(self, envs: dict) -> None:
        from cooperagents.env.apptainer import ApptainerEnv

        if (
            sys.platform != "linux" or not hasattr(os, "O_PATH")
            or any(type(env) is not ApptainerEnv for env in envs.values())
            or len({env.root for env in envs.values()}) != 2
        ):
            self._events.emit(next(iter(self._authors)), Channel.SHARED_TESTS, Kind.TRANSPORT_ERROR)
            raise ChannelInfrastructureError("Shared tests require two distinct Apptainer task environments")
        workers = tuple(self._authors)
        for worker, env in envs.items():
            peer = self._events.peers[worker]
            try:
                env.prepare_shared_tests(workers, self.root, self.evidence_root)
                probe = (
                    # A process with CAP_SYS_ADMIN could remount a read-only
                    # bind, so the mount flags alone are insufficient.
                    "caps=$(awk '$1 == \"CapPrm:\" {print $2}' /proc/self/status) && "
                    "[[ $caps =~ ^[0-9a-fA-F]{16}$ ]] && (( (16#$caps & (1 << 21)) == 0 )) && "
                    "awk '"
                    '$5 == "/shared-tests" && $6 ~ /(^|,)ro(,|$)/ {base++} '
                    f'$5 == "/shared-tests/{worker}" && $6 ~ /(^|,)rw(,|$)/ {{own++}} '
                    f'$5 == "/shared-tests/{peer}" && $6 ~ /(^|,)ro(,|$)/ {{peer++}} '
                    "END {exit !(base == 1 && own == 1 && peer == 1)}' /proc/self/mountinfo"
                    f" && touch /shared-tests/{worker}/.mount-probe && rm /shared-tests/{worker}/.mount-probe"
                )
                result = self.execute(env, worker, probe, timeout=15)
                if result.exit_code != 0:
                    raise ValueError("Required private writable and read-only mounts were not established")
            except ChannelInfrastructureError:
                raise
            except Exception as exc:
                self._events.emit(worker, Channel.SHARED_TESTS, Kind.TRANSPORT_ERROR)
                raise ChannelInfrastructureError("Shared-test sandbox isolation preflight failed") from exc

    def begin(self, worker: str, step: int) -> None:
        with self._condition:
            self.check()
            author = self._authors[worker]
            author.epoch += 1
            author.busy = True
            author.step = step

    def complete(self, worker: str) -> None:
        with self._condition:
            author = self._authors[worker]
            author.busy = False
            self._requested[worker] = author.epoch
            self._condition.notify()

    def finish(self, worker: str) -> None:
        with self._condition:
            author = self._authors[worker]
            if author.finished:
                return
            author.finished = True
            author.busy = False
            author.epoch += 1
            self._requested[worker] = author.epoch
            for _, file, event, _ in self._pending[worker].values():
                self._events.emit(worker, Channel.SHARED_TESTS, Kind.UNAVAILABLE, file=file, related_event_id=event,
                                  reason=Reason.TERMINATED_BEFORE_OBSERVATION)
            self._pending[worker].clear()
            self._condition.notify()

    def finish_worker(self, worker: str, env) -> bool:
        """Finish publication and report detach faults without replacing the worker outcome."""
        try:
            self.finish(worker)
        except ChannelInfrastructureError as exc:
            self._error = exc
        try:
            env.finish_shared_tests(self._events.peers)
        except Exception:
            self._report_transport_error(worker)
            return False
        return True

    def poll(self, worker: str, step: int) -> tuple[list[str], list[str]]:
        with self._condition:
            self.check()
            author = self._authors[worker]
            notes = [f"[tests] A shared test was rejected ({reason.value})." for reason in sorted(author.warnings)]
            author.warnings.clear()
            deliveries = []
            peer = self._events.peers[worker]
            for path, (kind, file, event, revision) in sorted(self._pending[worker].items()):
                safe = json.dumps(f"/shared-tests/{peer}/{path}", ensure_ascii=True)
                notes.append(f"[tests] {peer} {kind.value} {safe} (revision {revision}).")
                if kind != Kind.WITHDRAWN:
                    deliveries.append(self._events.emit(worker, Channel.SHARED_TESTS, Kind.DELIVERED, step=step,
                                                       file=file, related_event_id=event))
            self._pending[worker].clear()
            return notes, deliveries

    def check(self) -> None:
        if self._error is not None:
            raise ChannelInfrastructureError("Shared-test publication failed") from self._error

    def close(self) -> None:
        try:
            for worker in self._authors:
                self.finish(worker)
        except ChannelInfrastructureError as exc:
            self._error = exc
        with self._condition:
            self._closing = True
            self._condition.notify()
        self._thread.join()
        try:
            self._temp.cleanup()
        except OSError:
            self._report_transport_error(next(iter(self._authors)))
        self.check()

    def _publish_loop(self) -> None:
        worker = next(iter(self._authors))
        retries: dict[str, tuple[int, int]] = {}
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._requested or self._closing)
                    if not self._requested:
                        return
                    worker = next(iter(self._requested))
                    epoch = self._requested.pop(worker)
                    author = self._authors[worker]
                    if author.busy or epoch != author.epoch:
                        continue
                try:
                    deadline = time.monotonic() + 2
                    files, rejected, identities = _scan(author.own, deadline)
                    if _scan(author.own, deadline) != (files, rejected, identities):
                        raise _Unstable
                except _OverLimit as exc:
                    with self._condition:
                        if not author.busy and author.epoch == epoch:
                            self._reject(worker, {exc.reason})
                    continue
                except PermissionError:
                    with self._condition:
                        if not author.busy and author.epoch == epoch:
                            self._reject(worker, {Reason.INVALID_FILE_TYPE})
                    continue
                except (_Unstable, OSError, RecursionError) as exc:
                    if isinstance(exc, OSError) and exc.errno not in {errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.ESTALE}:
                        raise
                    # Retry quiet authors without making the worker wait.
                    last_epoch, count = retries.get(worker, (-1, 0))
                    count = count if last_epoch == epoch else 0
                    with self._condition:
                        if count < 2 and not author.busy and author.epoch == epoch:
                            self._condition.wait(timeout=0.02)
                            if not author.busy and author.epoch == epoch:
                                self._requested.setdefault(worker, epoch)
                                retries[worker] = (epoch, count + 1)
                        elif author.finished and not author.busy and author.epoch == epoch:
                            self._events.emit(
                                self._events.peers[worker], Channel.SHARED_TESTS, Kind.UNAVAILABLE,
                                reason=Reason.TERMINATED_BEFORE_OBSERVATION,
                            )
                    continue
                self._publish(worker, epoch, files, rejected)
        except Exception as exc:
            self._error = exc
            if not isinstance(exc, ChannelInfrastructureError):
                self._report_transport_error(worker)

    def _report_transport_error(self, worker: str) -> None:
        try:
            self._events.emit(worker, Channel.SHARED_TESTS, Kind.TRANSPORT_ERROR)
        except ChannelInfrastructureError as exc:
            self._error = exc

    def _create_evidence_root(self) -> None:
        parent = self.evidence_root.parent
        parent.mkdir(mode=0o700, exist_ok=True)
        descriptor = os.open(parent, _DIRECTORY)
        try:
            _check_private(descriptor, 0o700)
            os.mkdir(self.evidence_root.name, mode=0o700, dir_fd=descriptor)
        finally:
            os.close(descriptor)

    def _reject(self, worker: str, reasons: set[Reason]) -> None:
        author = self._authors[worker]
        for reason in sorted(reasons - author.rejected):
            self._events.emit(worker, Channel.SHARED_TESTS, Kind.REJECTED, reason=reason, step=author.step)
            author.warnings.add(reason)
        author.rejected = reasons

    def _publish(self, worker: str, epoch: int, content: dict[str, bytes], rejected: set[Reason]) -> None:
        author = self._authors[worker]
        previous = author.snapshot
        revision = previous.revision + 1
        files = {path: SharedTestFile(path=path, revision=revision, content_sha256=sha256(data).hexdigest(), size_bytes=len(data))
                 for path, data in content.items()}
        changed = {path for path in files if path not in previous.files or
                   files[path].content_sha256 != previous.files[path].content_sha256}
        for path in files.keys() - changed:
            files[path] = previous.files[path]
        removed = previous.files.keys() - files.keys()
        candidate = None
        retained = {}
        if changed or removed:
            candidate = Path(tempfile.mkdtemp(prefix="revision-", dir=self.root))
            for path, data in content.items():
                target = candidate / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            for path in changed:
                digest = files[path].content_sha256
                if digest in self._retained or digest in retained:
                    continue
                descriptor, name = tempfile.mkstemp(prefix="evidence-", dir=self.root)
                with os.fdopen(descriptor, "wb") as blob:
                    blob.write(content[path])
                    blob.flush()
                    os.fsync(blob.fileno())
                retained[digest] = name
        with self._condition:
            if author.epoch == epoch and not author.busy:
                self._reject(worker, rejected)
                if candidate is not None:
                    if retained and not self._retained:
                        self._create_evidence_root()
                    for digest, name in retained.items():
                        os.replace(name, self.evidence_root / digest)
                        self._retained.add(digest)
                    retained.clear()
                    author.snapshot = _Snapshot(candidate, files, revision)
                    self._retired.append(previous)
                    candidate = None
                    for path in sorted(changed | removed):
                        if path in removed:
                            kind, file = Kind.WITHDRAWN, previous.files[path]
                        else:
                            kind = Kind.UPDATED if path in previous.files else Kind.PUBLISHED
                            file = files[path]
                        self._notify(worker, kind, file, revision)
            cleanup = [item for item in self._retired if not item.readers]
            self._retired = [item for item in self._retired if item.readers]
        for item in cleanup:
            shutil.rmtree(item.directory)
        if candidate is not None:
            shutil.rmtree(candidate)
        for name in retained.values():
            os.unlink(name)

    def _notify(self, worker: str, kind: Kind, file: SharedTestFile, revision: int) -> None:
        peer = self._events.peers[worker]
        event = self._events.emit(worker, Channel.SHARED_TESTS, kind, file=file, step=self._authors[worker].step)
        if self._authors[peer].finished:
            self._events.emit(peer, Channel.SHARED_TESTS, Kind.UNAVAILABLE, file=file, related_event_id=event,
                              reason=Reason.LATE_PUBLICATION)
        else:
            prior = self._pending[peer].get(file.path)
            if prior is not None:
                self._events.emit(worker, Channel.SHARED_TESTS, Kind.SUPERSEDED, file=prior[1], related_event_id=prior[2])
            self._pending[peer][file.path] = (kind, file, event, revision)
