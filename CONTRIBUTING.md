# Contributing to ds41-fast

Thanks for helping! Bug reports, docs fixes, tests, tools and engine work are all welcome, and most of them need no DGX Spark.

- **Small fix?** Open a PR.
- **Big feature or new default?** Open an issue first, so we can agree on the approach before you spend a weekend on it.
- **Not finished, or not sure?** Open a draft PR and ask.

## Set up

You need Clang, Python 3 and a [Rust toolchain](https://rustup.rs), on Linux or macOS. None of the tests in the table needs a GPU or the model weights.

```bash
git clone https://github.com/knapcio/ds41-fast.git
cd ds41-fast
git switch -c my-change
```

## Test your change

Run the row that matches your change. CI runs all of these on every PR.

| You changed | Run |
| :--- | :--- |
| Docs | `python3 -B tests/test_doc_links_host.py` |
| The server (`front/`) | `make test-front` |
| The engine (`src/`, `include/`, `kernels/`) or `scripts/` | `make -j8 test-host TEST_JOBS=8` |
| `tools/` | `python3 -B -m unittest discover -s tools -p "test_*.py"`<br>`python3 -B tools/test_tools_offline.py` |
| `pack/` or `sim/` | `make test-pack` or `make test-sim` |

CI also runs Clippy, memory checks (`make test-asan`) and a scan for private data. The exact commands are in [ci.yml](.github/workflows/ci.yml).

**CUDA code:** CI has no GPU. If you have a Spark, also run `make cuda-check` and the GPU test for the part you changed (`grep -E '^test-.*-gpu:' Makefile` lists them). If you don't, write "no GPU run" in the PR and we'll work out together who can test it.

**Bug fixes:** say how to reproduce the bug and what happens after the fix. A test that fails without the fix is ideal.

## Keep the output exact

By default, ds41-fast is lossless: a change must not alter the model's output by a single bit (0-ULP). [Precision and verification](docs/quality.md) explains what that covers.

- **If the output changes,** say so in the PR and put the change behind a setting that is off by default.
- **If you add a `DS41_*` setting,** describe it in [docs/tuning.md](docs/tuning.md) with its default. New engine behavior normally starts switched off, and becomes the default once measurements support it.
- **If all Sparks need the same value,** mention that in the PR.

## Measure a speedup

Speed drifts between server starts, so one run before and one run after can't show a small gain. Use four starts in the order **old, new, new, old** (ABBA), with the same Sparks, settings and prompts, and no other traffic.

[`speedbench`](https://github.com/knapcio/speedbench) does the timing and compares the answers. Start the old build, then run this from the `speedbench` folder:

```bash
python3 -m speedbench run --mode full --metrics --url http://127.0.0.1:8199 \
  --label old --block old1 --out old1.json
```

Repeat it for `new1`, `new2` and `old2`, restarting the server with the right build each time. Then compare:

```bash
python3 -m speedbench compare --a old1.json old2.json --b new1.json new2.json
```

In the PR, please include:

- **All four runs,** including slow ones. If you drop a run, say why.
- **The setup:** number of Sparks, switch or ring, CUDA build, GPU clock cap (ours is 2,200&nbsp;MHz), both commits, and every setting that isn't the default.
- **Proof of the same output:** the `OUTPUT IDENTITY` line from `compare`. It covers the text at temperature 0. For a changed kernel, add a GPU test that compares the old and new results bit for bit.
- **What got slower,** if anything did. A trade-off can still be worth merging.

A result of "no measurable difference" is useful too. For other workloads, see [Qualify and measure](docs/running.md#qualify-and-measure).

## Open the PR

- **Keep it to one change.** Put unrelated cleanups in a separate PR.
- **Say what you didn't test.** It tells us what to check and doesn't count against you.
- **Remove private data** from code, logs and screenshots: IP addresses, hostnames, usernames, personal paths, keys and prompts. In examples, use `spark-01` and `198.51.100.11`.
- **Leave `CHANGELOG.md` alone.** We update it for each release.

Contributions are released under the [MIT License](LICENSE).
