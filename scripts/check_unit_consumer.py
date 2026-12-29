"""Exercise Gaia's public SI conversions with an independent Cargo resolver."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", action="store_true", help="test the published versions")
    options = parser.parse_args()
    scripts = Path(__file__).resolve().parent
    root = scripts.parent
    packages = {"gaia": root, "gaia-cartesian": root / "crates/gaia-cartesian"}
    deps = ['aequitas = { version = "0.14", default-features = false }']
    expected = {}
    for key, folder in packages.items():
        package = tomllib.loads((folder / "Cargo.toml").read_text())["package"]
        name, version = package["name"], package["version"]
        expected[name] = version
        source = f'version = "={version}"' if options.registry else f'path = {json.dumps(str(folder))}'
        deps.append(f'{key} = {{ package = "{name}", {source}, default-features = false }}')
    with tempfile.TemporaryDirectory(prefix="gaia-typed-") as work:
        client = Path(work)
        (client / "src").mkdir()
        shutil.copyfile(scripts / "regressions/typed_units.rs", client / "src/main.rs")
        (client / "Cargo.toml").write_text(
            '[package]\nname = "check-typed-consumer"\nversion = "0.1.0"\nedition = "2024"\n'
            'publish = false\n[workspace]\n[dependencies]\n' + "\n".join(deps) + "\n"
        )
        subprocess.run(["cargo", "run"], cwd=client, check=True, timeout=480)
        resolved = tomllib.loads((client / "Cargo.lock").read_text())["package"]
        for name, version in expected.items():
            matches = [p for p in resolved if p["name"] == name]
            if len(matches) != 1 or matches[0]["version"] != version:
                raise ValueError(f"{name} must resolve exactly once at {version}")
            registry = matches[0].get("source", "").startswith("registry+")
            if registry != options.registry:
                raise ValueError(f"unexpected source for {name}")


if __name__ == "__main__":
    main()
