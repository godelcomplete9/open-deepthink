# RSI demo sample (illustrative; deliberately insecure)

Three input directories, in several formats (PDF, Word, Markdown, text, JSON):

- `policies/`: four policy documents. Clause ids are prefixed with the document name.
- `repos/`: a collection of three repositories with planted defects. Secrets are placeholders.
- `social/`: role-level profiles. `hr_export_individuals.json` shows that individual and psychometric data is dropped, not analysed.

Rebuild with `python scripts/build_rsi_demo.py`. In the web UI, click **Load demo** in the RSI tab.

```powershell
deepthink rsi --demo --offline
```
