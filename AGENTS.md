# AGENTS.md

Mandatory working rules for every AI Coding Agent operating on this repository (`SMS-Spam-Detection`).

# MANDATORY PRE-TASK CHECKLIST

> **Mandatory rule (not optional):** No AI Coding Agent may start implementation, modify files, execute destructive commands, or make architectural decisions before completing this pre-task protocol.

**Before doing ANY task, every agent MUST read:**

1. `AGENTS.md` (this file)
2. `PROJECT_STATE.md` (local-only persistent state in the repository root)
3. Relevant `.private-agent/skills/*/SKILL.md` files (selected on demand via `.private-agent/README.md` based on the task)

Then inspect the actual source code and Git status (`git status`, `git branch`, uncommitted changes) before implementation. If either `AGENTS.md` or `PROJECT_STATE.md` is missing or inaccessible, inform the user instead of silently skipping or inventing state.

### Reusable Agent Startup Checklist

- [ ] Read `AGENTS.md`.
- [ ] Read `PROJECT_STATE.md`.
- [ ] Identify and read relevant skills in `.private-agent/skills/*/SKILL.md`.
- [ ] Inspect relevant source code.
- [ ] Check Git branch and working tree.
- [ ] Review unfinished work and existing changes.
- [ ] Understand task scope and acceptance criteria.
- [ ] Only then begin implementation.

### Agent Startup Response

At the beginning of every new task, after completing the checks above, briefly report:
- Project context understood and current implementation status verified.
- Relevant skills loaded.
- Git working tree status.
- Task scope understood, plus any conflicts, missing information, or risks.

*(For trivial questions that require no project modifications, answer directly without unnecessary inspection, but complete the checklist before any project-related decision or edit.)*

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

- **Private context & skills are LOCAL ONLY:** `PROJECT_STATE.md`, `.private-agent/`, `.agents/skills.json`, and any private agent handoff/progress files MUST remain excluded in `.gitignore` and MUST NEVER be staged, committed, or pushed to any remote repository.
- **`AGENTS.md` policy:** This file contains general repository instructions (no private data or session state) and may be committed to Git.
- **Branch policy:** Never push directly to `main` or force-push `main`. Work on feature branches (`feat/*`) and use Pull Requests.
- **Ask before mutating Git:** Do not automatically commit, push, rebase, or reset Git unless explicitly authorized by the user for that action.
- **Excluded artifacts:** Never commit raw data (`data/`), trained models (`models/`), Hydra outputs (`outputs/`), `.env`, or local prompt files (`prompt.md`).

## 4. Optional Local Skills & Workflows (On-Demand)

If a local `.private-agent/` directory exists in this workspace (gitignored, local-only):

- Consult `.private-agent/README.md` for the skill index and activation matrix.
- Load **only the relevant Skill** from `.private-agent/skills/<skill-name>/SKILL.md` (or workflow from `.private-agent/workflows/<workflow>.md`) when the task needs it — do not preload all Skills for every turn.
- Antigravity discovers `.private-agent/skills/` automatically via the local-only `.agents/skills.json` manifest; other coding agents can read the relevant `SKILL.md` directly on demand.

## 5. Verification Before Completing a Task

After completing any code or configuration task, run relevant checks (as applicable):

```bash
ruff check .
ruff format --check .
pytest -v
```

Only mark a task `COMPLETED` in `PROJECT_STATE.md` after verification passes.

**Mandatory report sync:** Whenever source code, configuration, tests, CI/Docker files are changed or `python -m spam_detection.train` is re-run, you MUST update `reports/project_report.md` (metrics, parameters, verification results, commentary, and change log) and keep `WORKLOG_TODO.md` up to date.

## 6. Multi-Agent Handoff Protocol

### After completing a significant task
Update `PROJECT_STATE.md` with:
- Updated module/task statuses (`COMPLETED`, `IN PROGRESS`, `PENDING`, `BLOCKED`, `NEEDS VERIFICATION`).
- Files created or modified.
- Any new technical decisions or discovered issues/bugs.
- Verified testing results and refreshed next actions.

### Before ending a session or handing off to another agent
1. Stop starting new implementation tasks.
2. Update `PROJECT_STATE.md` with the exact stopping point, incomplete work, modified/uncommitted files, unresolved issues, and ordered next actions so the next agent can resume without prior chat history.
3. Verify private context and skill files remain ignored (`git check-ignore -v PROJECT_STATE.md .private-agent/README.md .agents/skills.json` and `git status --short`).
4. Provide a concise handoff summary to the user.
