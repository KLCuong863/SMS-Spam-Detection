# AGENTS.md

Mandatory working rules for every AI Coding Agent operating on this repository (`SMS-Spam-Detection`).

## 1. Session Startup Protocol

Before making any code edits or running mutating commands, every agent MUST:

1. Read `AGENTS.md` (this file).
2. Read `PROJECT_STATE.md` in the repository root (local-only persistent state) if it exists.
3. Inspect the actual repository state (`git status`, `git branch`, recent commits, and relevant source files) before making assumptions.
4. Verify the previous agent's reported progress against actual files on disk.
5. Identify completed, in-progress, and pending tasks, and pick the highest-priority unfinished task.
6. Report your understanding briefly before making significant architectural or multi-file changes.
7. Continue from the recorded stopping point without repeating completed work.

## 2. Core Engineering & Safety Rules

- **Verify against source code:** Never assume documentation matches implementation; inspect actual files first.
- **Follow existing conventions:** Respect the `src`-layout (`src/spam_detection/`), Hydra config (`conf/config.yaml`), `ruff` formatting/linting rules in `pyproject.toml`, and team workflow in `works/nguyentacchung.md` and `CONTRIBUTING.md`.
- **Avoid unnecessary refactoring:** Stay strictly within the scope of the active task.
- **Preserve unfinished work:** Never overwrite, reset, or discard uncommitted changes or another agent's in-progress work without explicit user authorization.
- **Preserve technical decisions:** Do not alter documented architectural decisions in `PROJECT_STATE.md` without explaining and documenting the reason.
- **No fabricated results:** Never claim a feature, build, test, or environment works without actually running and observing it. Mark unverified items explicitly as untested.
- **No secrets in context or Git:** Never write API keys, tokens, passwords, or `.env` contents into `PROJECT_STATE.md`, `AGENTS.md`, or tracked files.

## 3. Git & Privacy Rules

- **Private context files are LOCAL ONLY:** `PROJECT_STATE.md` and any private agent handoff/progress files MUST remain excluded in `.gitignore` and MUST NEVER be staged, committed, or pushed to any remote repository.
- **`AGENTS.md` policy:** This file contains general repository instructions (no private data or session state) and may be committed to Git.
- **Branch policy:** Never push directly to `main` or force-push `main`. Work on feature branches (`feat/*`) and use Pull Requests.
- **Ask before mutating Git:** Do not automatically commit, push, rebase, or reset Git unless explicitly authorized by the user for that action.
- **Excluded artifacts:** Never commit raw data (`data/`), trained models (`models/`), Hydra outputs (`outputs/`), `.env`, or local prompt files (`prompt.md`).

## 4. Verification Before Completing a Task

After completing any code or configuration task, run relevant checks (as applicable):

```bash
ruff check .
ruff format --check .
pytest -v
```

Only mark a task `COMPLETED` in `PROJECT_STATE.md` after verification passes.

## 5. Multi-Agent Handoff Protocol

### After completing a significant task
Update `PROJECT_STATE.md` with:
- Updated module/task statuses (`COMPLETED`, `IN PROGRESS`, `PENDING`, `BLOCKED`, `NEEDS VERIFICATION`).
- Files created or modified.
- Any new technical decisions or discovered issues/bugs.
- Verified testing results and refreshed next actions.

### Before ending a session or handing off to another agent
1. Stop starting new implementation tasks.
2. Update `PROJECT_STATE.md` with the exact stopping point, incomplete work, modified/uncommitted files, unresolved issues, and ordered next actions so the next agent can resume without prior chat history.
3. Verify private context files remain ignored (`git check-ignore -v PROJECT_STATE.md` and `git status --short`).
4. Provide a concise handoff summary to the user.
