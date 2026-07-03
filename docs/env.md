# Environment notes

## Python environment (rebuilt 2026-07-03)

The repository was moved from `~/llm-alpha-leakage` to
`~/Desktop/Quant/llm-alpha-leakage` at some point, which broke the existing
`.venv`: virtualenv scripts hard-code the venv's absolute path in their
shebang lines, so every entry point (`pip`, `pytest`, ...) pointed at the old
location and failed with `bad interpreter`. The interpreter symlink itself
(`.venv/bin/python3.12 -> /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12`)
was still valid, which made the breakage look intermittent.

Fix applied:

```bash
rm -rf .venv
uv venv .venv --python /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12
uv pip install --python .venv/bin/python -e ".[dev]"
```

This recreates the venv in place with the same base interpreter
(python.org framework CPython 3.12.9) and the exact pinned dependencies from
`pyproject.toml`. `uv` was chosen over the pyenv shim because the machine has
had broken pyenv builds before; the framework build is known-good.

If the repo is moved again, recreate the venv the same way rather than trying
to patch shebangs.

### macOS hidden-flag trap (uv + Python >= 3.12.7)

After the rebuild, `import llm_leakage` intermittently failed with
`ModuleNotFoundError` even though the editable install's `.pth` file existed
in site-packages with the correct content. Cause: the `.pth` files were
carrying the macOS `UF_HIDDEN` file flag (visible via `ls -lO`, inherited from
uv's cache through clonefile), and Python 3.12.7+ deliberately **skips hidden
`.pth` files** as a security hardening measure — silently, so nothing reports
the skip. Fix:

```bash
chflags nohidden .venv/lib/python3.12/site-packages/*.pth
```

If imports from this venv ever break again with the `.pth` seemingly intact,
check `ls -lO` for the `hidden` flag first.

The flag is not applied just once: something re-applies it minutes after it is
cleared (most plausibly iCloud "Desktop & Documents" syncing, since the repo
lives under `~/Desktop`). `chflags nohidden` is therefore only a temporary
fix. The durable fix in this venv is a
`.venv/lib/python3.12/site-packages/sitecustomize.py` shim that appends
`<repo>/src` to `sys.path` directly — module imports are unaffected by the
hidden flag, so the shim keeps working whatever the flag state. If the venv is
ever recreated, recreate the shim too (or move the repo out of an
iCloud-synced folder, which removes the cause).

## Baseline at branch point (`preprint`, 2026-07-03)

- `python --version`: 3.12.9
- `pytest tests`: 42 passed in ~26 s
- `mypy --strict src`: clean, 16 source files

## API keys

`.env` (gitignored, loaded by python-dotenv at the entry points) currently
defines `GOOGLE_API_KEY` and `GROQ_API_KEY`. The multi-model extension reads
`TOGETHER_API_KEY` or `OPENROUTER_API_KEY` for the OpenAI-compatible provider
endpoint; export one of those (or add it to `.env`) before launching the new
model runs.
