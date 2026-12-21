"""Linux entry host for mac-1. The trusted publisher verifies signatures before SSH."""
import base64
from contextlib import contextmanager, suppress
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import sys

MAX_PACKAGE = 32 << 20
MAX_MANIFEST = 8192
HASH = re.compile(r"[0-9a-f]{64}")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def manifest(raw):
    require(0 < len(raw) <= MAX_MANIFEST, "manifest size")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    require(isinstance(doc, dict) and doc.get("channel") == "mac-1", "wrong channel")
    require(type(doc.get("version")) is int and doc["version"] > 0, "version")
    require(type(doc.get("size")) is int and 0 < doc["size"] <= MAX_PACKAGE, "size")
    require(isinstance(doc.get("sha256"), str) and HASH.fullmatch(doc["sha256"]), "hash")
    require(isinstance(doc.get("signature"), str) and
            base64.b64decode(doc["signature"], validate=True), "signature")
    if "team_key" in doc:
        require(isinstance(doc["team_key"], str) and HASH.fullmatch(doc["team_key"]), "team key")
    return doc


@contextmanager
def locked(directory):
    require(directory.anchor == "/" and len(directory.parts) > 1 and
            ".." not in directory.parts, "unsafe directory")
    # Resolve each component without following symlinks. Keep the same directory
    # descriptor for the advisory lock, every read, and the atomic rename.
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    fd = os.open("/", flags)
    try:
        for part in directory.parts[1:]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield fd
    finally:
        os.close(fd)


def read(fd, name, limit):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=fd), "rb") as src:
        info = os.fstat(src.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "unsafe file")
        require(0 < info.st_size <= limit, "file size")
        data = src.read(limit + 1)
        require(len(data) == info.st_size, "unstable file")
        return data


def install(fd, name, data):
    tmp = ".pending-" + secrets.token_hex(16)
    target = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
    try:
        with os.fdopen(target, "wb") as out:
            out.write(data)
            out.flush()
            os.fchmod(target, 0o644)
            os.fsync(target)
        os.replace(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
        os.fsync(fd)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(tmp, dir_fd=fd)


def store(directory: Path, operation: str, expected: str, digest: str, data: bytes):
    team = operation.startswith("team-")
    operation = operation[5:] if team else operation
    require(operation in ("probe", "upload", "switch"), "operation")
    require(HASH.fullmatch(expected) and HASH.fullmatch(digest), "invalid digest")
    with locked(directory) as fd:
        latest = read(fd, "latest.json", MAX_MANIFEST)
        entry = manifest(latest)
        if team:
            require("team_key" in entry, "team channel not initialized")
            raw = read(fd, "team.json", MAX_MANIFEST)
            current = manifest(raw)
            require(current.get("team_key") == entry["team_key"], "team key mismatch")
        else:
            raw, current = latest, entry
        require(hashlib.sha256(raw).hexdigest() == expected, "latest changed")
        if operation == "probe":
            require(not data, "unexpected payload")
            require(os.access(".", os.W_OK, dir_fd=fd), "directory not writable")
        elif operation == "upload":
            require(0 < len(data) <= MAX_PACKAGE and
                    hashlib.sha256(data).hexdigest() == digest, "upload digest")
            try:
                previous = read(fd, digest, MAX_PACKAGE)
            except FileNotFoundError:
                install(fd, digest, data)
            else:
                require(previous == data, "conflicting package")
        else:
            new = manifest(data)
            require(new["version"] > max(current["version"], entry["version"]), "non-increasing version")
            require(new["sha256"] == digest, "manifest digest")
            package = read(fd, digest, MAX_PACKAGE)
            require(len(package) == new["size"] and
                    hashlib.sha256(package).hexdigest() == digest, "package mismatch")
            if team:
                require(new.get("team_key") == entry["team_key"], "team key mismatch")
                install(fd, "team.json", data)
            else:
                require("team_key" not in entry, "legacy entry is frozen")
                if "team_key" in new:
                    require(new["version"] == 20010, "invalid bridge version")
                    # Seed the new endpoint before older apps can discover it.
                    # A retry after an interrupted rename must reuse that exact seed.
                    try:
                        seed = read(fd, "team.json", MAX_MANIFEST)
                    except FileNotFoundError:
                        install(fd, "team.json", data)
                    else:
                        require(seed == data, "conflicting team manifest")
                install(fd, "latest.json", data)


if __name__ == "__main__":
    directory, operation, expected, digest = sys.argv[1:]
    limit = MAX_PACKAGE if operation in ("upload", "team-upload") else MAX_MANIFEST
    store(Path(directory), operation, expected, digest, sys.stdin.buffer.read(limit + 1))
