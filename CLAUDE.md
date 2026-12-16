# Project rules

## Workspace Hygiene

- Put every temporary script, log and output inside `./scratch/`. Nothing temporary goes anywhere else in the repo.
- Delete what you put there once the result is verified. A `SessionEnd` hook in `.claude/settings.json` also empties `./scratch/` and removes `tmpclaude-*-cwd` files, then recreates `./scratch/.gitkeep`.
- Never keep evidence, keys or data in `./scratch/`; it is wiped at the end of every session.
