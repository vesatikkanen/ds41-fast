<!-- Thanks for helping! Short answers are fine, and draft PRs are welcome. Delete anything that doesn't apply.
     Guide: https://github.com/knapcio/ds41-fast/blob/main/CONTRIBUTING.md -->

**Type** (pick one)

- [ ] Bug fix
- [ ] Performance
- [ ] Feature
- [ ] Docs or tests

## What and why

<!-- 1-3 sentences: what problem does this solve, and what do users get? Link the issue: "Fixes #123". -->

## Output and defaults

**Model output**

- [ ] Same as before, bit for bit (0-ULP)
- [ ] Changes: <!-- what changes, and when -->
- [ ] Not affected (docs, tests, tools)

**Default behavior**

- [ ] Same as before
- [ ] Same as before unless you set: `DS41_...`
- [ ] Changes: <!-- what changes, and for how many Sparks -->

## How I checked it

<!-- Commands and results, for example "make test-front: all passed". For a bug fix: how you reproduced it, and what
     happens now. -->

**Not tested:** <!-- for example "no GPU run" or "only on two Sparks". This helps us and doesn't count against you. -->

## Measurements (performance PRs only)

<!-- Restart the server for each run, in this order. List every run, including slow ones. -->

| Test | Old, run 1 | New, run 2 | New, run 3 | Old, run 4 |
| :--- | ---: | ---: | ---: | ---: |
| <!-- one chat, tok/s --> | | | | |

- **Setup:** <!-- number of Sparks, switch or ring, CUDA build, GPU clock cap, old and new commit -->
- **Settings and command:** <!-- flags that differ from the defaults, and the exact benchmark command -->
- **Same output:** <!-- how you compared old and new, for example "T=0, 30/30 prompts identical" -->

## Before you submit

- [ ] One focused change
- [ ] New or changed `DS41_*` settings are in `docs/tuning.md`
- [ ] No private addresses, hostnames, personal paths, keys or prompts in the code, logs or this text
