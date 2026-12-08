# scripts/

CLI entry points. Naming convention (drives .claude/settings.json approval rules):
- `download_*.py`  - anything that fetches data/models (always needs human approval)
- `gpu_*.py` / `launch_*.py` - anything that uses a GPU (needs approval + cost estimate)
