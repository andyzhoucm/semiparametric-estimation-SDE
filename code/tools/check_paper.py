"""Check manuscript dependencies and documentation from a fresh checkout."""

import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
paper = ROOT / "paper"
errors = []
source = (paper / "main.tex").read_text(encoding="utf-8")
source = re.sub(r"(?<!\\)%[^\n]*", "", source)
for asset in re.findall(r"\\includegraphics(?:\[.*?\])?\{([^}]+)\}", source):
    if not (paper / asset).is_file():
        errors.append(f"Missing figure: {asset}")
if re.search(r"\\(?:input|include)\s*\{", source):
    errors.append("The manuscript must compile from a single TeX source.")
labels = re.findall(r"\\label\{([^}]+)\}", source)
refs = re.findall(r"\\(?:eq)?ref\{([^}]+)\}", source)
cites = re.findall(r"\\cite\w*(?:\[[^\]]*\])*\{([^}]+)\}", source)
keys = {key.strip() for group in cites for key in group.split(",")}
bib = (paper / "main.bib").read_text(encoding="utf-8")
entries = re.findall(r"@\w+\s*\{\s*([^,\s]+),", bib)
for kind, defined, used in (("label", labels, refs), ("citation", entries, keys)):
    for key, count in Counter(defined).items():
        if count > 1:
            errors.append(f"Duplicate {kind}: {key}")
    for key in sorted(set(used) - set(defined)):
        errors.append(f"Undefined {kind}: {key}")

for pattern in ("*.md", "code/*.md", "code/results/*.md", "code/followup/*.md"):
    for doc in ROOT.glob(pattern):
        for url in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if "://" not in url and not (doc.parent / url.split("#")[0]).exists():
                errors.append(f"Broken link in {doc.name}: {url}")

if errors:
    raise SystemExit("\n".join(errors))
print(f"Verified {len(labels)} labels, {len(keys)} citations and local links.")
