#!/usr/bin/env python3
"""Apply the K31 compatibility patch to the exact, pinned vLLM runtime."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Directory containing vllm/")
    parser.add_argument(
        "--check", action="store_true", help="Validate without installing"
    )
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parent
    manifest = json.loads((bundle / "backend-manifest.json").read_text())
    root = args.root
    if root is None:
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.origin:
            parser.error("vllm is not installed; specify --root")
        root = Path(spec.origin).parent.parent
    root = root.resolve()
    states = {}
    for relative, hashes in manifest["files"].items():
        path = root / relative
        actual = digest(path) if path.is_file() else "missing"
        if actual == hashes["before_sha256"]:
            states[relative] = "before"
        elif actual == hashes["after_sha256"]:
            states[relative] = "after"
        else:
            parser.error(f"Refusing unknown runtime file: {path} (sha256={actual})")
    if set(states.values()) == {"after"}:
        print("Already patched; all file hashes verified.")
        return
    if set(states.values()) != {"before"}:
        parser.error(
            "Mixed baseline/patched files; restore the baseline before applying"
        )
    # Stage and verify the entire result before changing any installed file.
    with tempfile.TemporaryDirectory(prefix="k31-api-compat-") as staging:
        stage = Path(staging)
        for relative in states:
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / relative, target)
        subprocess.run(
            [
                "patch",
                "--batch",
                "--fuzz=0",
                "-p1",
                "-i",
                str(bundle / "backend.patch"),
            ],
            cwd=stage,
            check=True,
        )
        for relative, hashes in manifest["files"].items():
            if digest(stage / relative) != hashes["after_sha256"]:
                parser.error(f"Patched hash mismatch: {relative}")
            compile((stage / relative).read_text(), relative, "exec")
        if args.check:
            print(
                "Baseline and complete staged patch verified; no installed files changed."
            )
            return
        for relative in states:
            shutil.copy2(stage / relative, root / relative)
    print("Applied and verified K31 compatibility patch. Restart backend API workers.")


if __name__ == "__main__":
    main()
