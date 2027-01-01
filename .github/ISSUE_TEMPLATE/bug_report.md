---
name: Bug report
about: Something crashes, gives wrong output or is slower than it should be
title: ""
labels: bug
---

<!-- Thanks for reporting! Fill in what you can. A partial report is better than none.
     Please remove IP addresses, hostnames, usernames, keys and private prompts first. -->

## What happened

<!-- What did you do, what did you expect, and what did you get? Paste the exact error message. -->

## How to reproduce it

<!-- The smallest request or steps that show it. Does it happen every time, sometimes, or only after hours of use? -->

## Your setup

- **Version or commit:** <!-- for example v0.22.0 -->
- **Sparks:** <!-- 1, 2, 3 or 4; with a switch or in a ring -->
- **CUDA build:** <!-- 13.0.88 (default) or 13.5.79 -->
- **GPU driver and kernel:** <!-- nvidia-smi and uname -r -->
- **Changed settings:** <!-- anything in DS41_ENV that differs from the example file, or "none" -->
- **Last version that worked:** <!-- if you know it -->

## Logs

<!-- If the server stopped or won't start, please add these before you restart it:
     - on every Spark, the first line with FATAL and about 20 lines around it, from ~/.cache/ds41-fast-cluster/rank*.log
     - on the first Spark, the output of: curl -sS http://127.0.0.1:8199/health -->

```text

```
