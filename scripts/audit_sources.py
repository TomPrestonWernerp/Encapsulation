"""Static audit: read, but NEVER execute the supplied config.py (it creates directories on import)."""
import ast
import hashlib
import json
from pathlib import Path


def audit():
    root = Path(__file__).resolve().parents[1]
    source = root / "vendor" / "original"
    config = root / "vendor" / "provided" / "config.py"
    tree = ast.parse(config.read_text(encoding="utf-8-sig"))
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        if isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    entries = []
    for path in sorted(source.glob("*.py")):
        text = path.read_text(encoding="utf-8-sig")
        code = ast.parse(text)
        required = {alias.name for node in ast.walk(code) if isinstance(node, ast.ImportFrom)
                    and node.module == "config" for alias in node.names}
        entries.append({"file": path.name, "lines": len(text.splitlines()),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "config_symbols_missing": sorted(required - names)})
    quzhou = {}
    for version in ("quzhou", "quzhou_1026"):
        directory = root / "vendor" / version
        manifest = json.loads((directory / "source_manifest.json").read_text(encoding="utf-8"))
        mismatches = [name for name, expected in manifest["sha256"].items()
                      if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected]
        if mismatches:
            raise ValueError(f"{version} source SHA256 mismatch: {mismatches}")
        quzhou[version] = {"file_count": len(manifest["sha256"]), "sha256_verified": True}
    return {"config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(), "scripts": entries,
            "quzhou_deliveries": quzhou}


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
