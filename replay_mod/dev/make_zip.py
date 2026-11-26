"""Build the zip a player installs: BalatroReplay/ with the mod's runtime files only (no dev/ folder).

    python replay_mod/dev/make_zip.py [OUT.zip]      (default: BalatroReplay-<version>.zip next to this script's parent)
"""
import json
import sys
import zipfile
from pathlib import Path

MOD = Path(__file__).resolve().parent.parent
FILES = ["BalatroReplay.json", "main.lua", "config.lua", "README.md", "LICENSE"]


def main() -> int:
    ver = json.loads((MOD / "BalatroReplay.json").read_text(encoding="utf-8"))["version"]
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else MOD.parent / f"BalatroReplay-{ver}.zip"
    names = list(FILES) + sorted(f"src/{p.name}" for p in (MOD / "src").glob("*.lua"))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.write(MOD / n, f"BalatroReplay/{n}")
    print(f"{out}: {len(names)} files, {out.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
