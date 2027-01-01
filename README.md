# ds41-fast ⚡

**Run [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on one to four NVIDIA DGX Sparks: original weights, lossless, with or without a switch.**

There is no framework underneath. A custom C++/CUDA engine runs the model, the Sparks talk to each other over 200G RoCE, and a small Rust server speaks the OpenAI and Anthropic APIs. One or two Sparks keep the most used experts in RAM and read the others from the SSD.

There is no Docker image and no Python or PyTorch stack: just two self-contained binaries, `ds41-serve` and `libds41_fast.so`, in `~/ds41-run/`, with no system-wide installs.

Version **v0.22.1** · [Changelog](CHANGELOG.md) · [Quick start](#-quick-start) · [Docs](#-docs)

## 🧭 Pick your topology

| Topology | You need | One chat, average | One chat, code | First token, cached 32K prompt |
| :--- | :--- | ---: | ---: | ---: |
| **[TP=4 Switched](docs/tp4.md)** (default) | 4 Sparks, 200G RoCE switch | [older results](docs/tp4.md#results) | — | — |
| **[TP=4 Switchless Ring](docs/switchless-ring.md)** | 4 Sparks, 4 cables, own build | 117.0&nbsp;tok/s | 130.5&nbsp;tok/s | 0.07&nbsp;s |
| **[TP=3 Switchless Ring](docs/tp3.md)** | 3 Sparks, 3 cables | 93.0&nbsp;tok/s | 100.3&nbsp;tok/s | 0.09&nbsp;s |
| **[TP=2](docs/tp2.md)** | 2 Sparks, 1 cable | 59.4&nbsp;tok/s | 64.9&nbsp;tok/s | 0.18&nbsp;s |
| **[TP=1](docs/tp1.md)** | 1 Spark | 21.8&nbsp;tok/s | 22.9&nbsp;tok/s | 0.97&nbsp;s |

TP is the number of Sparks that share the model. A pack of the weights only works for the number of Sparks it was made for.

TP=4 Switched was not measured again for v0.22.0. How the others were measured is [below](#-performance).

## ✨ What you get

- **Lossless:** original weights, and the same output alone or under load ([what that covers](docs/quality.md))
- **Fast:** 117&nbsp;tok/s for one chat, and up to 128 concurrent chats by default (up from 64) reaching ~656&nbsp;tok/s aggregate (~6.0&nbsp;tok/s per chat vs ~439&nbsp;tok/s / ~7.6&nbsp;tok/s at 64 chats in v0.21.0), on four Sparks in a cable ring
- **Fast edits:** rewriting a whole file runs at ~610&nbsp;tok/s (`T=0`) or ~206&nbsp;tok/s (`T=1`) for one chat on four Sparks in a ring
- **Long context:** up to 1M tokens per request and 128K tokens per answer
- **Prefix caching:** a new turn on a cached prompt of 32K tokens gets its first token after 0.07&nbsp;s with four Sparks and about 1&nbsp;s with one
- **Vision:** PNG, JPEG and WebP, up to 1,024 images in a conversation, nothing extra to download
- **Three APIs:** OpenAI Chat Completions and [Responses](docs/running.md#responses-api), Anthropic Messages (works with Claude Code), with streaming and tool calls

All of this is on by default. You can also [turn vision off](docs/vision.md#enable-or-disable-vision), [steer the model with a GLP vector](docs/glp.md) or [change any setting](docs/tuning.md).

## 📊 Performance

Default settings, vision on, CUDA 13.5.79 build, GPU clock capped at 2,200&nbsp;MHz. Speeds are in tok/s: four Sparks are the average of two starts on the final release build, one Spark is from the final-build verification run, and two and three Sparks are two-start averages from an earlier v0.22.0 build (with final-build checks on [benchmarks](docs/benchmarks.md#against-v0210)).

| Test | TP=4 Switchless Ring | TP=3 Switchless Ring | TP=2 | TP=1 |
| :--- | ---: | ---: | ---: | ---: |
| One chat, average | 117.0 | 93.0 | 59.4 | 21.8 |
| One chat, prose | 99.6 | 78.4 | 52.6 | 20.4 |
| One chat, code | 130.5 | 100.3 | 64.9 | 22.9 |
| 4 chats, all together | 197.6 | 153.9 | 101.5 | 26.1 |
| 16 chats, all together | 319.7 | 248.8 | 146.7 | — |
| First token, cached 2K prompt | 0.07&nbsp;s | 0.09&nbsp;s | 0.17&nbsp;s | 1.11&nbsp;s |
| First token, cached 32K prompt | 0.07&nbsp;s | 0.09&nbsp;s | 0.18&nbsp;s | 0.97&nbsp;s |

One chat, 4 chats and 16 chats are [`speedbench`](https://github.com/knapcio/speedbench) `balanced` with default reasoning effort (`low`): 18 prompts in 6 categories (4- and 16-chat rows show aggregate decode tok/s; one Spark was tested up to 8 chats at 27.3&nbsp;tok/s). Earlier versions of this page used `--effort high` and other tests, so do not compare their numbers directly with these. For "cached", the same long prompt comes again with a new ending.

With four Sparks in a ring, default slot capacity rises from 64 to 128 (~656&nbsp;tok/s aggregate / ~6.0&nbsp;tok/s per chat at 128 chats vs ~439&nbsp;tok/s / ~7.6&nbsp;tok/s at 64 chats in v0.21.0), and a new prompt of 128K tokens is read at ~16,570&nbsp;tok/s.

[Old against new, and how it was measured](docs/benchmarks.md#against-v0210). More: [benchmarks and methods](docs/benchmarks.md), and the results of each topology on its page.

## 🚀 Quick start

Run everything from **rank 0**, the first Spark. It needs SSH without a password to every Spark, including itself, and about 1.1&nbsp;TB of free disk space. One Spark needs no SSH.

1. **Pick a topology** in the table above and cable the Sparks as its page shows.
2. **[Set up and build](docs/running.md#from-hugging-face-to-the-first-request)** the engine and the server (initializes `hosts` and `WORLD` for the later steps). For the numbers above, use the [CUDA 13.5.79 build](docs/running.md#optional-side-by-side-cuda-13579-build-ptx-9192).
3. **[Download and pack](docs/running.md#2-pin-the-checkpoint-and-pack-all-ranks)** the model for your number of Sparks.
4. **[Copy](docs/running.md#3-distribute-and-verify-each-rank)** each Spark its share. For steps 3 and 4 with one or two Sparks, see [TP=1](docs/tp1.md#pack-the-model) or [TP=2](docs/tp2.md#pack-the-model).
5. **Configure and launch** (pick the template matching your node count and verify the TP size in `--dry-run` matches your pack):

```bash
WORLD=4   # set to 1, 2, 3, or 4 to match your cluster
example=scripts/cluster.conf.example
if (( WORLD < 4 )); then example="scripts/cluster${WORLD}.conf.example"; fi
cp -n "$example" cluster.conf
"${EDITOR:-vi}" cluster.conf                       # hosts, addresses, RDMA devices
scripts/cluster_start.sh --config cluster.conf --dry-run
scripts/cluster_start.sh --config cluster.conf

curl -fsS http://127.0.0.1:8199/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Say hello."}],"reasoning_effort":"none","max_tokens":64}'
```

The number of hosts in the file selects the topology. To stop, run `scripts/cluster_stop.sh --config cluster.conf`.

The server listens on `127.0.0.1:8199` on rank 0 only and has no authentication. Cached prefixes are shared between requests, so [turn caching off](docs/running.md#multi-turn-prefix-caching) if your users must be kept apart.

**Upgrading?** [Keep your packs](docs/running.md#upgrading-from-an-earlier-version). The old script names (`cluster_4x_start.sh` and so on) still work.

## 📚 Docs

| Your topology | Every topology | Background |
| :--- | :--- | :--- |
| [TP=4 Switched](docs/tp4.md) | [Operations](docs/running.md) | [Architecture](docs/architecture.md) |
| [TP=4 Switchless Ring](docs/switchless-ring.md) | [Tuning](docs/tuning.md) | [Design notes](docs/design-notes.md) |
| [TP=3 Switchless Ring](docs/tp3.md) · [TP=2](docs/tp2.md) · [TP=1](docs/tp1.md) | [Vision](docs/vision.md) · [GLP steering](docs/glp.md) | [Benchmarks](docs/benchmarks.md) · [Quality](docs/quality.md) · [Tools](tools/README.md) |

## 🙏 Credits and license

ds41-fast builds on the work of many others, among them DeepSeek AI, NVIDIA, Andy Shu, Patrick Moorhead, MiaAI-Lab, Christopher Owen, Jason (@jasonchen18616) and Matt Suiche. [Credits](CREDITS.md) names everyone, with links.

The code uses the [MIT License](LICENSE). Model weights are a separate download under their upstream terms.
