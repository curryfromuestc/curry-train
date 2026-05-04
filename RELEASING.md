# Release process

curryTrain follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html) and a two-permanent-branch workflow.

## Branches

| Branch | Purpose |
|--------|---------|
| `main` | Stable, tagged releases only. No direct commits. |
| `dev`  | Integration branch. New work lands here first. |
| `feature/*` | Short-lived branches off `dev`, merged back via PR. |
| `hotfix/*`  | Short-lived branches off `main` for urgent fixes; merged to both `main` (release) and `dev` (catch-up). |

`main` and `dev` are permanent. `feature/*` and `hotfix/*` are conventions; you create them as needed and delete them after merge.

## Versioning

SemVer: `MAJOR.MINOR.PATCH`.

| Bump | When |
|------|------|
| MAJOR | Incompatible plugin or template-framework API changes (Runtime protocol break, skill rename that breaks routing, plugin manifest restructure that breaks installs). |
| MINOR | Additive changes that don't break existing usage: new skills, new primitive implementations, new agents, new template helpers, expanded methodology docs. |
| PATCH | Bug fixes, documentation edits, skill-description refinements that improve triggering accuracy without changing behavior. |

Pre-1.0 (`0.x.y`):

- A `0.x` bump may include breaking changes.
- A `0.x.y` patch is bug-fix-only.
- Treat the API as fluid until `1.0.0`.

Post-1.0 the rules above apply strictly.

## Release flow (cutting a new version from `dev`)

1. **Branch a release.**

   ```bash
   git checkout dev && git pull
   git checkout -b release/0.2.0
   ```

2. **Finalize CHANGELOG.md.** Move the `[Unreleased]` content under a new `[0.2.0] - YYYY-MM-DD` heading; add a fresh empty `[Unreleased]` at the top. Update the link references at the bottom.

3. **Bump version in three places** (must stay in sync):

   - `.claude-plugin/plugin.json` → `"version"`
   - `.claude-plugin/marketplace.json` → `"metadata.version"`
   - `template/pyproject.toml` → `[project] version`

4. **Open PR `release/0.2.0 → main`** for review. After review, fast-forward (or squash) merge.

5. **Tag the merge commit on main.**

   ```bash
   git checkout main && git pull
   git tag -a v0.2.0 -m "Release v0.2.0"
   git push origin v0.2.0
   ```

6. **Cut a GitHub Release** from the tag; paste the new CHANGELOG entry as the release notes body.

7. **Sync `dev`** so the version bump and release note are visible to ongoing work.

   ```bash
   git checkout dev && git merge main && git push
   ```

## Hotfix flow

For an urgent fix on an already-released version:

1. `git checkout main && git checkout -b hotfix/0.2.1`
2. Fix the issue. Add a new `[0.2.1]` entry to `CHANGELOG.md`. Bump the patch version in the three files above.
3. PR `hotfix/0.2.1 → main`. Merge. Tag `v0.2.1`. Cut a release.
4. `git checkout dev && git merge main` to bring the fix forward.

## What goes on which branch

- **Direct push to `main`**: never. Only release / hotfix merges.
- **Direct push to `dev`**: small documentation edits and skill description tweaks are acceptable; anything bigger should land via a feature branch + PR.
- **Feature branch**: any new skill, new primitive implementation, new agent, new template helper, refactoring of more than ~50 lines.

## Release-note style

Each `CHANGELOG.md` version entry sticks to the Keep-a-Changelog categories: Added / Changed / Deprecated / Removed / Fixed / Security. One line per change, present tense, user-visible focus. Skip implementation-detail notes that don't affect users.

## Initial bootstrap (done for v0.1.0)

The very first commit lives on `main` and represents the v0.1.0 baseline. `dev` is branched off `main` immediately so future work has a place to integrate.
