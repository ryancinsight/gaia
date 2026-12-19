#!/usr/bin/env python3
"""Regenerate or check `Cargo.lock` against the source set CI actually resolves.

# The trap this exists for

This repository is normally worked on inside the Atlas stack, whose
`.cargo/config.toml` carries a `[patch]` overlay redirecting every first-party
dependency to a local working tree. Cargo discovers that config by walking up
from the *current directory*, so any `cargo` command run from inside the stack
picks it up -- including anything that rewrites the lock.

A lock written with the overlay active has the `source = ...` line of every
first-party dependency **stripped**, because those dependencies resolved to
local paths rather than to git or the registry. Committing it leaves packages
such as `leto` or `moirai-runtime` with no source at all. CI has no overlay, so
it re-resolves, and every `--locked` job fails with

    error: cannot update the lock file ... because --locked was passed

which names neither the cause nor the fix. That message is also what a merely
*stale* lock produces -- one pinning first-party revisions whose versions no
longer satisfy the manifests -- so the two failures are indistinguishable from
the log alone (KW-CI-087).

This is not limited to deliberate regeneration. *Any* cargo invocation that
updates the lock while the overlay is active flattens it -- an ordinary
`cargo check` inside the stack is enough, which is how it happens in practice:
nobody sets out to rewrite the lock. Treat a modified `Cargo.lock` after routine
work as suspect and run `--check` before staging it.

Both are fixed the same way: regenerate from outside the overlay. This script
does that by running cargo from a temporary directory that is not underneath the
stack root, which is the whole mechanism -- there is no flag that disables config
discovery.

# Usage

    scripts/lockfile.py --check         # verify the committed lock, offline
    scripts/lockfile.py --check-staged  # fast index-only check, for pre-commit
    scripts/lockfile.py --regenerate    # rewrite it correctly (needs network)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
LOCKFILE = REPOSITORY / "Cargo.lock"
MANIFEST = REPOSITORY / "Cargo.toml"



def local_package_names() -> set[str]:
    """Names of the packages this workspace builds from its own tree.

    These are the only packages a correct lock records without a `source`.
    Read from the manifests rather than from `cargo metadata` so the staged
    check stays a text scan.
    """
    manifest = tomllib.loads(MANIFEST.read_text(encoding="utf-8"))
    names = set()
    if "package" in manifest:
        names.add(manifest["package"]["name"])
    for pattern in manifest.get("workspace", {}).get("members", []):
        for member in REPOSITORY.glob(pattern):
            member_manifest = member / "Cargo.toml"
            if member_manifest.is_file():
                package = tomllib.loads(member_manifest.read_text(encoding="utf-8"))
                names.add(package["package"]["name"])
    return names


def flattened_packages(lock_text: str) -> list[str]:
    """Packages the lock resolves to a local path outside this workspace.

    Every dependency CI resolves carries a `source`: the crates.io registry
    or a git URL. A dependency with none was resolved to a local directory,
    which only the Atlas overlay does. Counting git sources instead would
    reject a lock whose first-party providers all come from crates.io.
    """
    local = local_package_names()
    lock = tomllib.loads(lock_text)
    return sorted(
        f"{package['name']} {package['version']}"
        for package in lock.get("package", [])
        if "source" not in package and package["name"] not in local
    )


def describe_flattened(packages: list[str]) -> str:
    shown = ", ".join(packages[:8])
    more = f" and {len(packages) - 8} more" if len(packages) > 8 else ""
    return f"{shown}{more}"


def run_outside_the_overlay(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    """Run cargo with a working directory outside the stack root.

    Cargo resolves `.cargo/config.toml` by walking up from the working
    directory, never from `--manifest-path`, so this is what excludes the
    overlay. Running from the repository itself would silently include it.
    """
    with tempfile.TemporaryDirectory() as neutral_directory:
        return subprocess.run(
            ["cargo", *arguments, "--manifest-path", str(MANIFEST)],
            cwd=neutral_directory,
            capture_output=True,
            # `text=True` alone decodes with the locale codepage. Cargo emits
            # UTF-8, so on a Windows console (cp1252) subprocess's reader thread
            # dies on the first byte it cannot map and the captured stream is
            # lost. The verdict survives -- it comes from `returncode` -- but the
            # message explaining a failure does not, which is the one moment it
            # is needed.
            encoding="utf-8",
            errors="replace",
            check=False,
        )


def check() -> int:
    if not LOCKFILE.is_file():
        print(f"error: {LOCKFILE} does not exist", file=sys.stderr)
        return 1

    flattened = flattened_packages(LOCKFILE.read_text(encoding="utf-8"))
    if flattened:
        print(
            "error: Cargo.lock resolves dependencies outside this workspace to\n"
            f"local paths: {describe_flattened(flattened)}.\n"
            "\n"
            "It was regenerated with the Atlas stack overlay active, which\n"
            "resolves those dependencies to local paths and drops their\n"
            "sources. CI has no overlay and will fail every --locked job.\n"
            "\n"
            "Fix: scripts/lockfile.py --regenerate",
            file=sys.stderr,
        )
        return 1

    completed = run_outside_the_overlay(
        ["metadata", "--locked", "--format-version", "1", "--all-features"]
    )
    if completed.returncode != 0:
        print(
            f"error: the committed Cargo.lock does not resolve under --locked "
            f"(every dependency has a source, so it is stale rather than "
            f"flattened).\n"
            f"\n"
            f"The pinned versions or revisions no longer satisfy the manifests'\n"
            f"version requirements, so cargo must re-resolve and --locked\n"
            f"refuses. This is what blocks the benchmark baseline alignment.\n"
            f"\n"
            f"Fix: scripts/lockfile.py --regenerate\n"
            f"\n"
            f"cargo said:\n{completed.stderr.strip()}",
            file=sys.stderr,
        )
        return 1

    print("Cargo.lock resolves under --locked; every dependency has a source.")
    return 0


def check_staged() -> int:
    """Structural check of the *staged* `Cargo.lock`, for use from `pre-commit`.

    Deliberately does not run cargo. A pre-commit hook has to be fast enough that
    nobody reaches for `--no-verify`, and the flattened lock has an unmistakable
    signature -- a dependency outside the workspace with no `source` -- that a
    text scan settles instantly. Staleness, the other failure `--check` detects, needs real
    resolution and stays a pre-push concern.

    Checking the *staged blob* rather than the working file is the point: the
    working copy may already have been repaired while the poisoned version sits
    in the index, and it is the index that becomes the commit.
    """
    staged = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--", "Cargo.lock"],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if staged.returncode != 0 or not staged.stdout.strip():
        return 0

    blob = subprocess.run(
        ["git", "show", ":Cargo.lock"],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if blob.returncode != 0:
        return 0

    flattened = flattened_packages(blob.stdout)
    if not flattened:
        return 0

    print(
        "error: the staged Cargo.lock resolves dependencies outside this\n"
        f"workspace to local paths: {describe_flattened(flattened)}.\n"
        "\n"
        "A cargo command run against a tree under the Atlas stack root rewrote\n"
        "it with the overlay active, which resolves those dependencies to local\n"
        "paths and drops their sources. Committing it now is what turns a\n"
        "working branch into one that can never be pushed.\n"
        "\n"
        "Fix: scripts/lockfile.py --regenerate, then stage the result.\n"
        "To commit anyway: SKIP_LOCKFILE_CHECK=1 git commit",
        file=sys.stderr,
    )
    return 1


def regenerate() -> int:
    completed = run_outside_the_overlay(["generate-lockfile"])
    if completed.returncode != 0:
        print(f"error: regeneration failed:\n{completed.stderr.strip()}", file=sys.stderr)
        return 1
    print("Cargo.lock regenerated outside the overlay.")
    return check()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="verify the committed lock")
    mode.add_argument("--regenerate", action="store_true", help="rewrite the lock correctly")
    mode.add_argument(
        "--check-staged",
        action="store_true",
        help="fast structural check of the staged lock, for pre-commit",
    )
    arguments = parser.parse_args()
    if arguments.regenerate:
        return regenerate()
    if arguments.check_staged:
        return check_staged()
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
