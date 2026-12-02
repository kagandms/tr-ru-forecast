# Agent Instructions — TR–RU Trade Forecast

## Environment & Dependencies
- Python >=3.11 (`pyproject.toml`, `uv.lock`, `Makefile`) + Next.js dashboard (`frontend/`).
- Setup: `make install` (or `make install-python` / `make install-frontend`).

## Commands
| Task | Command |
|------|---------|
| Run single Python test | `.venv/bin/pytest tests/path_to_test.py` |
| Run full Python tests | `make test` |
| Lint Python | `make lint` |
| Format Python | `make format` |
| Run FastAPI server | `make run-api` |
| Run / build frontend | `make run-frontend` / `make build-frontend` |
| Export M13 snapshot | `make m13-export-snapshot` |

## External References
| Need | File |
|------|------|
| Project overview & results | `README.md` |
| All developer & pipeline targets | `Makefile` |
| Milestone acceptance & verification reports | `docs/` |
| Formal forecasting specs | `specification/`, `TR_RU_Forecasting_Specification_Pack_v1.0/` |

## Key Conventions & Invariants
- Headline holdout results represent a **retrospective latest-vintage evaluation under deterministic lag rules** — never describe them as archival real-time replay.
- Preserve exporter/importer mirror-discrepancy data and frozen evaluation artifacts; when reproducing CV champion selection (`make m10-select`), pass a fresh `M10_OUTPUT_DIR` instead of overwriting frozen outputs.
- Keep `src/tr_ru_forecast/` passing `make test` and `make lint` (`ruff`) before committing.
- Never commit `.env` files, API credentials, or raw untracked data dumps; document env vars in `.env.example` only.
