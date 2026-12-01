# Official Data Access

The ten APMCM 2026 Problem B `.xlsb` workbooks are not redistributed in this repository. Visit the [APMCM official website](http://www.apmcm.org/), then navigate to Contest Problems, select 2026, and locate Problem B, *Dual-modal Temporal Information Fusion Modeling for Converter Steelmaking Process*, and its official attachments. Confirm that your intended use, storage, and redistribution of both the workbooks and any derived results are permitted by the organizer's terms. This package does not grant data rights.

Place the ten files together in a dedicated directory, preserving these exact names:

- `Attachment 1. Heat No. 6B03205.xlsb`
- `Attachment 2. Heat No. 6B03206.xlsb`
- `Attachment 3. Heat No. 6B03270.xlsb`
- `Attachment 4. Heat No. 6B03271.xlsb`
- `Attachment 5. Heat No. 6C02057.xlsb`
- `Attachment 6. Heat No. 6C02058.xlsb`
- `Attachment 7. Heat No. 6C02059.xlsb`
- `Attachment 8. Heat No. 6C02060.xlsb`
- `Attachment 9. Heat No. 6C02107.xlsb`
- `Attachment 10. Heat No. 6C02108.xlsb`

By default, commands look in `data/Data/`. Alternatively, set `BOF_DATA_DIR` to the absolute path of your data directory (PowerShell example):

```powershell
$env:BOF_DATA_DIR = 'D:\authorized-data\bof-problem-b'
python scripts/rebuild_reference_archive.py
```

The packaged reference manifest records the expected SHA-256 digest for each workbook. The reconstruction script requires exactly those ten `.xlsb` filenames and checks all digests before loading. If a file is missing, renamed, or differs, inspect your authorized source copy; do not alter the manifest to bypass the check.
