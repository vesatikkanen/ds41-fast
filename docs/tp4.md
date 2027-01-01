# Four Sparks with a switch (TP=4)

**The default setup, and the one we measure.** Each Spark holds a quarter of the model and reaches the other three through a 200G RoCE switch.

This page has only what is specific to this topology: hardware, network settings and results. The steps that all topologies share are in [Running ds41-fast](running.md).

- No switch? [Four Sparks in a cable ring](switchless-ring.md)
- Three Sparks? [TP=3](tp3.md)
- Two Sparks? [TP=2](tp2.md)
- One Spark? [TP=1](tp1.md)

## Hardware

- 4 × NVIDIA DGX Spark
- A switch with four 200G RoCEv2 ports
- One cable per Spark, from one of its two QSFP ports to the switch. The second port stays empty
- A management network (RJ-45 or Wi-Fi) for SSH

A QSFP port shows up as two RDMA devices, because it sits on two PCIe links. The engine uses both, so list both in `DS41_VERBS`.

## Network settings

Copy [`scripts/cluster.conf.example`](../scripts/cluster.conf.example) to `cluster.conf` and set three things, in rank order:

| Setting | Value |
| :--- | :--- |
| `DS41_HOSTS` | Your four SSH aliases |
| `DS41_PEERS` | The RoCE address of each Spark, with port, in place of `198.51.100.11` to `.14` |
| `DS41_VERBS` | The two devices of the connected port and their GID index, for example `rocep1s0f0:3,roceP2p1s0f0:3`. `ibv_devinfo` lists the devices |

Leave `DS41_RDMA_TRAFFIC_CLASS` at `0` unless your switch is set up for lossless RoCE ([details](tuning.md#rocev2-transport)).

Then follow [From Hugging Face to the first request](running.md#from-hugging-face-to-the-first-request) with `WORLD=4`.

### Check both rails on a lossless switch

**Use `106` on all four ranks if your switch maps DSCP 26 to priority 3, with priority flow control (PFC) on 3 and explicit congestion notification (ECN) enabled.** Keep `0` on a non-PFC fabric. If your network uses a different mapping, check it with the switch operator first. The [traffic class](tuning.md#rocev2-transport) is the whole IP field, not a queue number: `106 = (26 << 2) | 2` (DSCP 26 and ECT(0)).

Add `DS41_RDMA_TRAFFIC_CLASS=106` **inside the existing** `DS41_ENV=(...)` in `cluster.conf`. Keep it on one line. Starting from the four-Spark example, the line becomes:

```bash
DS41_ENV=(DS41_SPEC_K=5 DS41_ENGRAM_CACHE_MIB=8192 DS41_DRIVER_BURST_CAP_US=12000 DS41_ROCE_QP_TIMEOUT=14 DS41_RDMA_TRAFFIC_CLASS=106)
```

Here is one working setup with a MikroTik CRS812 (RouterOS 7.25.3), one 200G cable per Spark and MTU 9000 end to end:

| Where | What to verify |
| :--- | :--- |
| Both network interfaces on **each** Spark | Trust DSCP, not VLAN priority (PCP). DSCP 26 maps to priority 3 and 48 to 6. PFC is on for priority 3 only. |
| All four switch ports | Preserve DSCP (`trust-l3=keep`). Map 26 to traffic class 3 and 48 to class 6 for congestion notifications. Enable PFC transmit and receive on 3 and verify ECN is active on queue 3. Global Ethernet pause is off. |
| All four rank logs | Look for `tc=106` in the dual-rail mesh line. This confirms the engine setting, not the switch mapping. |

On each Spark, use `show_gids` to match each RDMA device to the intended local interface, address and RoCEv2 index. Recheck after a link change. The launcher passes the same `DS41_VERBS` list to every rank; a valid index on one Spark can point elsewhere on another. Check both interfaces, not just the first one. For example, with the interface names from one Spark:

```bash
show_gids
for nic in enp1s0f0np0 enP2p1s0f0np0; do
    mlnx_qos -i "$nic"
    ethtool -S "$nic" | grep -E 'rx_prio[03]_(bytes|buf_discard|pause):'
done
```

Run the counter check before and after a long prompt. If priority 0 buffer drops grow while priority 3 bytes stay flat, check the marking and trust settings on both rails. PFC on priority 3 cannot protect traffic classified as priority 0. Compare `packet_seq_err` and `roce_adp_retrans` under each device's `ports/1/hw_counters/` in `/sys/class/infiniband/`. Pause frames and ECN marks alone are not packet drops. Some counters are shared by both functions of one physical port, so check before adding them together.

### Pictures behind a switch

On a switchless ring, pictures use the cables. **Behind a switch they still go over TCP** to the addresses in `DS41_PEERS`, and so does the part of the prompt with the picture. If that network is slow, for example Wi-Fi, running answers wait, and a delay of more than 30&nbsp;s stops the engine. Two ways out:

- use addresses on the 200G network in `DS41_PEERS`, or
- send pictures over RDMA, on all four Sparks. Add `DS41_VISION_ROCE_BCAST=1` **inside** the parentheses of your `DS41_ENV=( ... )` in `cluster.conf`. A second `DS41_ENV=` line would replace all your other settings.

It is off by default because it has not been run on four Sparks behind a switch yet. On two and three Sparks and on a ring of four the same way is the default and tested.

## Results

**v0.15.0, measured on 2026-12-22** on four DGX Sparks behind a 200G switch: default settings, no `DS41_ENV` overrides, CUDA 13.5.79 build with `libcublasLt` 13.11.0.59, vision on, GLP off, GPU clock capped at 2,200&nbsp;MHz.

### SparkModelBench

**SparkIndex 2.3: 95.3.** All seven lanes of [SparkModelBench](https://github.com/enntity/sparkmodelbench) at low reasoning effort, suite `7db91d665a6b` ([submission](https://github.com/Enntity/sparkmodelbench/pull/167)).

| Lane | Result |
| :--- | :--- |
| Decode, one stream | **136.8** code · **84.3** prose · **187.1** structured tok/s (15 of 15 gates) |
| Concurrency, 1 / 2 / 4 / 8 requests | 103.8 / 135.5 / 208.7 / **301.0**&nbsp;tok/s |
| Staggered C4, median | **13.54&nbsp;s**, 4 of 4 streams complete |
| Quality | 10 of 12 tasks |
| 2-hop needles, 16K to 128K | 24 of 24 in 49.07&nbsp;s |
| Prompt NLL, lower is better | 1.29618 short · 0.55353 at 32K · 0 non-finite |

| Cold prompt | 8K | 32K | 64K | 128K | 256K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Prefill, tok/s | 12,318 | 17,143 | 17,736 | **17,986** | 17,486 |

### sparkDash

[`sparkDash`](https://github.com/MiaAI-Lab/sparkDash): 400 output tokens per stream, and cold, unique prompts for prefill.

| Streams | Total | Per stream | TTFT |
| ---: | ---: | ---: | ---: |
| 8 | 213.7&nbsp;tok/s | 28.3&nbsp;tok/s | 340&nbsp;ms |
| 16 | 295.0&nbsp;tok/s | 19.2&nbsp;tok/s | 331&nbsp;ms |
| 32 | 409.2&nbsp;tok/s | 13.4&nbsp;tok/s | 642&nbsp;ms |
| 64 | **547.5&nbsp;tok/s** | 8.9&nbsp;tok/s | 911&nbsp;ms |

| Context | Prefill | TTFT |
| :--- | ---: | ---: |
| 4K | 12,262&nbsp;tok/s | 436&nbsp;ms |
| 8K | 15,422&nbsp;tok/s | 633&nbsp;ms |
| 16K | 16,851&nbsp;tok/s | 1.07&nbsp;s |
| 32K | 17,887&nbsp;tok/s | 1.93&nbsp;s |
| 64K | 18,339&nbsp;tok/s | 3.68&nbsp;s |
| 128K | **18,398&nbsp;tok/s** | 7.23&nbsp;s |
| 256K | 17,849&nbsp;tok/s | 14.79&nbsp;s |

These prompts are synthetic. Real text uses the model's experts differently, so its rate can differ: the SparkModelBench rows above use real prose. With a GLP vector loaded, prefill rates differ too.

`speedbench`, prefix caching and results of earlier releases are in [Benchmarks](benchmarks.md).
