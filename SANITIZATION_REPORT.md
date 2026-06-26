# Sanitization report

This GitHub release package was created from a local TITAN QSVC analysis archive with the following exclusions and changes:

## Excluded

- Raw TITAN abstract datasets under `data/raw/`.
- Cached PubMedBERT embeddings.
- Full kernel matrices and model artifacts.
- Local machine-specific artifact directories.
- Large intermediate outputs not required for reproducing the code path.

## Included

- Source code and scripts.
- Toy data.
- Tests.
- Sanitized configuration templates.
- Summary tables and figures.

## Sanitized

- Local absolute model path `D:/TITAN-SR/models/...` was replaced in `configs/titan_6000.example.yaml` with an environment-variable style placeholder.
- The real balanced TITAN data path is retained only as an example comment; the data file itself is not included.

## Local-path handling

Summary CSV files originally embedded absolute Windows workstation artifact paths from a local `D:` project root. These machine-specific prefixes have been stripped, leaving relative artifact paths beginning with `artifacts`. The remaining relative paths are retained for provenance only; they are not required to run the package and do not reference raw data contents.
