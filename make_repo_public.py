"""Remove saved review history and product titles before publishing. Run from the folder containing app.py."""
import gzip
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
models = root / "models"
manifest_path = models / "manifest.json"
if not manifest_path.exists():
    raise SystemExit("models/manifest.json not found. Put this file next to app.py.")

# 1. Keep only the header row of the two record-level files
for name in ("history_store.csv.gz", "product_titles.csv.gz"):
    path = models / "xgboost" / name
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        header = handle.readline()
    path.write_bytes(gzip.compress(header.encode("utf-8"), mtime=0))

# 2. Update the checksums, otherwise the app refuses the changed files
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
for name in ("xgboost/history_store.csv.gz", "xgboost/product_titles.csv.gz"):
    manifest["files"][name] = hashlib.sha256((models / name).read_bytes()).hexdigest()
manifest["public_copy"] = "review history and product titles removed"
manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

# 3. Let Git include the models; data and secrets stay excluded
ignore = root / ".gitignore"
lines = ignore.read_text(encoding="utf-8").splitlines() if ignore.exists() else []
lines = [x for x in lines if not x.strip().lstrip("!").startswith("models/")
         and not x.startswith("# model artifacts")]
for rule in ("data/raw/*", "data/interim/*", "data/processed/*", "*.zip", "*.parquet",
             ".env", ".streamlit/secrets.toml", ".venv/", "venv/", "__pycache__/"):
    if rule not in lines:
        lines.append(rule)
ignore.write_text("\n".join(lines) + "\n", encoding="utf-8")

# 4. Say so in the README
readme = root / "README.md"
text = readme.read_text(encoding="utf-8")
if "**Public copy.**" not in text:
    note = ("> **Public copy.** The saved review history and product titles have been removed, so predictions "
            "run without past product or reviewer activity unless an upload supplies it. Test results without "
            "any history: ROC-AUC 0.793 (0.931 with it), and 29% of non-suspicious reviews wrongly flagged "
            "(16% with it). Other results and statements about the history table describe the full private version.")
    first, _, rest = text.partition("\n")
    readme.write_text(f"{first}\n\n{note}\n{rest}", encoding="utf-8")

print("Done. History and titles emptied; manifest, .gitignore and README updated.")