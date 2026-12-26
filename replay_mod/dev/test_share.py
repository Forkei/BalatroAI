"""Headless interchange and rejection tests. Run with Python from any directory."""
import io
import json
import subprocess
import tempfile
import zipfile
import zlib
from pathlib import Path

MOD = Path(__file__).resolve().parents[1]
base = dict(schema="balatro-replay/3",
            header=dict(seed="97NRJ29H", deck="BLUE", stake="BLUE",
                        result=dict(outcome="WON", ante=12)),
            moves=[dict(i=1, ante=1, kind="select", rpc=[["select", {}]])])
manifest = json.dumps(base)
snap = 'return {["GAME"]={["seed"]="abc",},["cardAreas"]={},["STATE"]=1,}'
dense = json.dumps(dict(base, snapshots={"0": "snaps/s0000.jkr"}))


def archive(*extra, data=manifest, prefix="", method=8):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", method) as z:
        z.writestr(prefix + "replay.json", data)
        for key, value in extra:
            z.writestr(key, value)
    return out.getvalue()


link = zipfile.ZipInfo("snaps/link.jkr")
link.external_attr = 0o120777 << 16
bad = [archive((p, "x")) for p in ("../escape", "/abs", "C:/file", "a\\..\\x", "a/../x", "a:b")]
bad += [archive((link, "outside")), archive()[:-1], archive(method=0).replace(b"BLUE", b"PINK"),
        archive().replace(b"replay.json", b"../evil.lua", 1),
        archive(data="{}"), archive(data=dense), archive(data=dense.replace("snaps/", "../")),
        archive(("snaps/s0000.jkr", snap + " os.exit()"), data=dense),
        archive(("snaps/s0000.jkr", "return (function() error(1) end)()"), data=dense),
        archive(("large", bytes(8_000_001))),
        archive(*[(str(i), b"") for i in range(4096)]),
        archive(*[(str(i), bytes(7_000_000)) for i in range(10)])]
with tempfile.TemporaryDirectory(dir=MOD.parent) as tmp:
    path = Path(tmp)
    vector = bytes(range(256)) * 500 + manifest.encode() * 100
    (path / "vector").write_bytes(vector)
    for level in (0, 1, 9):
        (path / f"vector{level}").write_bytes(zlib.compress(vector, level, wbits=-15))
    for i, data in enumerate(bad):
        (path / f"{i}.zip").write_bytes(data)
    (path / "old.zip").write_bytes(archive(("folder/snaps/s0000.jkr", zlib.compress(snap.encode(), wbits=-15)),
                                           ("folder/main.lua", "error()"), prefix="folder/", data=dense))
    (path / "root.zip").write_bytes(archive(method=0))
    (path / "replay.json").write_text(manifest)
    subprocess.run(["luajit", "dev/t_share.lua", tmp, str(len(bad))], cwd=MOD, check=True)
    with zipfile.ZipFile(path / "export.zip") as z:
        assert z.testzip() is None
        assert sorted(z.namelist()) == ["replay.json", "snaps/s0000.jkr"]
        assert json.loads(z.read("replay.json"))["header"] == base["header"]
    print(f"PASS {len(bad)} rejected archives and sharing round trip")
