"""Build the RSI demo sample in examples/demo (policies, repositories, social-engineering profiles).

Usage (from the repo root)::

    python scripts/build_rsi_demo.py

Every file is illustrative and contains deliberate defects. Secrets are
placeholders. The PDFs and the .docx are generated here so the sample shows
that inputs may be any format that contains text.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "examples" / "security"
SURFACE = ROOT / "examples" / "security_surface"
DEMO = ROOT / "examples" / "demo"

IDENTITY_STANDARD = """IDENTITY VERIFICATION STANDARD (illustrative)

PRINCIPLES
§1 Purpose: this standard protects accounts and payments from impersonation.

POLICIES
§2 The help desk must verify identity by a callback to the number on file before any password reset.
§3 Changes to vendor bank details must be approved by two people and confirmed by a callback to a known number.
§4 Urgent requests from executives never skip identity verification.
"""

HELP_DESK = """SOCIAL-ENGINEERING PROFILE: SUPPORT ROLES (illustrative)

Authorized by: Chief Information Security Officer
Scope: help desk and reception procedures
Date: 2026-11-30

Role: help desk
Headcount: 6
Channels: phone, chat
Can: reset passwords, enroll MFA devices, unlock accounts
Verification: employee id, date of birth
Public exposure: yes
Training: none

Role: reception
Channels: in person, phone
Can: issue visitor badges
Verification: photo id in person
Training: annual

Requests marked urgent by an executive are handled the same day.
"""

FINANCE = """Role: accounts payable
Headcount: 3
Channels: email
Can: change vendor bank details, release payments
Approvals: 1
Verification: none
Training: annual

Reporting channel: none
Phishing simulation: no
"""

AUTH_NOTE = """# Assessment note

Procedure: Password resets are recorded in the ticket system.
"""

INDIVIDUALS = """{
  "people": [
    {"name": "(any individual)", "mbti": "ENFP", "big_five": {"openness": 0.8},
     "biography": "This file shows that individual profiles are dropped, not analysed."}
  ]
}
"""

HR_PORTAL = {
    "server.js": """const crypto = require('crypto');
const express = require('express');
const cors = require('cors');

const app = express();
app.use(cors({ origin: '*' }));

app.post('/login', (req, res) => {
  const digest = crypto.createHash('md5').update(req.body.password).digest('hex');
  res.json({ ok: digest.length > 0 });
});

app.get('/report', (req, res) => {
  res.json(eval(req.query.expr));
});

app.listen(3000, '0.0.0.0');
""",
    "config.json": """{
  "logging": false,
  "debug": true
}
""",
    ".env": "SESSION_SECRET=demo-not-a-real-secret\n",
}
INFRA = {
    "deploy.sh": """#!/bin/sh
# Illustrative deploy script with deliberate defects.
chmod -R 777 /srv/hr-portal
""",
    "enable_rdp.ps1": (SURFACE / "repo" / "scripts" / "enable_rdp.ps1").read_text(encoding="utf-8")
    if (SURFACE / "repo" / "scripts" / "enable_rdp.ps1").exists()
    else "",
}


def write_pdf(path: Path, text: str) -> None:
    import fitz  # PyMuPDF, an open-deepthink dependency

    doc = fitz.open()
    lines = text.splitlines()
    for start in range(0, len(lines), 48):
        page = doc.new_page()
        page.insert_textbox(
            fitz.Rect(56, 56, 540, 790), "\n".join(lines[start : start + 48]), fontsize=10
        )
    doc.save(str(path))
    doc.close()


def write_docx(path: Path, text: str) -> None:
    body = "".join(
        f'<w:p><w:r><w:t xml:space="preserve">{escape(line)}</w:t></w:r></w:p>'
        for line in text.splitlines()
    )
    files = {
        "[Content_Types].xml": (
            '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>'
        ),
        "_rels/.rels": (
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>'
        ),
        "word/document.xml": (
            '<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f"<w:body>{body}</w:body></w:document>"
        ),
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(name, content)


def main() -> None:
    if DEMO.exists():
        shutil.rmtree(DEMO)
    pol, repos, soc = DEMO / "policies", DEMO / "repos", DEMO / "social"
    for d in (pol, repos, soc):
        d.mkdir(parents=True)
    write_pdf(
        pol / "access_and_logging_policy.pdf",
        (SRC / "institution_access_policy.txt").read_text(encoding="utf-8"),
    )
    shutil.copy(SRC / "incident_response_runbook.txt", pol / "incident_response_runbook.md")
    shutil.copy(
        SRC / "network_segmentation_standard.txt", pol / "network_segmentation_standard.txt"
    )
    write_docx(pol / "identity_verification_standard.docx", IDENTITY_STANDARD)

    shutil.copytree(
        SURFACE / "repo", repos / "payments-api", ignore=shutil.ignore_patterns("__pycache__")
    )
    for name, files in (("hr-portal", HR_PORTAL), ("infra-scripts", INFRA)):
        (repos / name).mkdir()
        for fname, content in files.items():
            (repos / name / fname).write_text(content, encoding="utf-8")

    write_pdf(soc / "support_roles.pdf", HELP_DESK)
    (soc / "finance_roles.txt").write_text(FINANCE, encoding="utf-8")
    (soc / "assessment_note.md").write_text(AUTH_NOTE, encoding="utf-8")
    (soc / "hr_export_individuals.json").write_text(INDIVIDUALS, encoding="utf-8")
    (DEMO / "README.md").write_text(
        "# RSI demo sample (illustrative; deliberately insecure)\n\n"
        "Three input directories, in several formats (PDF, Word, Markdown, text, JSON):\n\n"
        "- `policies/`: four policy documents. Clause ids are prefixed with the document name.\n"
        "- `repos/`: a collection of three repositories with planted defects. Secrets are placeholders.\n"
        "- `social/`: role-level profiles. `hr_export_individuals.json` shows that individual "
        "and psychometric data is dropped, not analysed.\n\n"
        "Rebuild with `python scripts/build_rsi_demo.py`. In the web UI, click **Load demo** in the RSI tab.\n\n"
        "```powershell\ndeepthink rsi --demo --offline\n```\n",
        encoding="utf-8",
    )
    print(f"demo written to {DEMO}")


if __name__ == "__main__":
    main()
