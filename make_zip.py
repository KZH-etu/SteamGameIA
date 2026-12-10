"""Builds the submission archive Group_XX_DS_Project.zip (run from anywhere: python make_zip.py)."""
import zipfile
from pathlib import Path

GROUP = "02"
ROOT = Path(__file__).resolve().parent

# (file in the repository, path inside the zip)
files = [(f, f) for f in ["README.md", "requirements.txt", "config.py", "main.py",
                          "ai_governance/CONTRIBUTIONS.md", "ai_governance/PROMPT_LOG.md",
                          "ai_governance/AI_AUDIT.md"]]
files += [(f"notebooks/{nb.name}", f"notebooks/{nb.name}") for nb in sorted((ROOT / "notebooks").glob("*.ipynb"))]
files.append(("report/final_report.pdf", f"report/Report_Group_{GROUP}.pdf"))

zip_path = ROOT / f"Group_{GROUP}_DS_Project.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for src, dst in files:
        z.write(ROOT / src, dst)
        print(dst)
print(f"Saved: {zip_path.name} ({len(files)} files)")
