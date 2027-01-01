# One and two Sparks: details

How ds41-fast runs a model that is larger than the memory, what each change brought, and what it costs. To install and start, use the pages for [one Spark](tp1.md) and [two Sparks](tp2.md); the settings are in [tuning](tuning.md).

**How to read the numbers:** they are for single changes, each measured when it was made, so do not add them up. The results of a finished version are on the pages of [TP=1](tp1.md#results) and [TP=2](tp2.md#results). "Same output bits" means that a request gets exactly the same answer with and without the setting.

**Contents**

- [What v0.20.0 made faster](#what-v0200-made-faster)
- [Experts on the SSD](#experts-on-the-ssd)
- [Which expert leaves RAM](#which-expert-leaves-ram)
- [Decode steps](#decode-steps)
- [Drafts](#drafts)
- [Memory for experts](#memory-for-experts)
- [Prompts on one and two Sparks](#prompts-on-one-and-two-sparks)
- [Prompts on two Sparks](#prompts-on-two-sparks)
- [Prompts on one Spark](#prompts-on-one-spark)
- [Conversations and several requests](#conversations-and-several-requests)
- [Launcher, packer, tools and tests](#launcher-packer-tools-and-tests)
- [Fixes in detail](#fixes-in-detail)
- [Known limits](#known-limits)

## What v0.20.0 made faster

One change at a time against the same version without it, at 2,200&nbsp;MHz. **−** is less time per decode step, **+** is more tokens per second. All are on by default and keep the output. [Tuning](tuning.md) describes each setting. For three Sparks see [their page](tp3.md#short-next-turns-and-copied-drafts).

| Change | Setting | One Spark | Two Sparks |
| :--- | :--- | :--- | :--- |
| Sorted memory pages | `DS41_PAGE_KINDS` | prose −2.7 to −2.9%, code −1.4 to −1.6% | about −3% |
| `wq_b`, `wo_a`, `wo_b` and the W2 of the shared expert kept once, packed | `DS41_DENSE_ONE_COPY` | prose −2.2%, code about −1.5% | prose −1.1 to −1.6%, code −0.9 to −1.6%; first token of prompts from 32K about 1% later |
| Better reads from the SSD | `DS41_OFFLOAD_ALIGNED_READS` | prose −1.5%, code and four chats −3% | about −0.6% |
| Better plan for drafts, temperature above 0 | `DS41_SAMPLED_STREAM_PLAN` | prose +2.0% | prose +1.5% |
| Better second drafts, temperature 0.7 | `DS41_SAMPLED_SIBLING` | prose +2.4% | prose +2.3% |
| Copied and longer drafts | `DS41_EDIT_COPY`; one: `DS41_TP2_PREFILL_BANK_SLOTS=20`, two: `DS41_GREEDY_LONG_DRAFTS` | structured text, edits and agents about +2% | the same +5.0%, code +4.6%, at temperature 0 |
| Weights loaded while nothing else reads | `DS41_GAP_L2PF`, `DS41_TP2_STREAM_L2PF` | prose −0.7% together | prose −1.3% and −0.5% |
| Read-ahead for new prompts | `DS41_OFFLOAD_ROUTER_PRED=2` | – | prose and agents −0.7%, code −1.5%; prompts that come again: no change |
| Attention starts earlier | `DS41_ATTN_L2PF_LATE_JOIN` | prose −1.0% | – |
| Read-ahead starts earlier | `DS41_OFFLOAD_ROUTER_PRED_FIRST` | prose −0.6% | – |
| Lighter drafts | `DS41_DRAFT_VOCAB` | English prose about −1% | English prose about −1% |
| No work behind the end of an answer that ends by itself | always on | 155&nbsp;ms per answer, 5% of a short tool call | 25&nbsp;ms, 3% |
| New chats | `DS41_TP2_NEW_CHAT` | first answer complete 65&nbsp;ms (prose) to 135&nbsp;ms (code) sooner | – |
| One chunk less for some long prompts | `DS41_PREFILL_LONG_ROWS` | – | first token of 17K new tokens 25% sooner, of 36.5K 9% |
| Pictures over the cable | `DS41_TP2_VISION_ROCE` | – | running answers wait less for a new picture if `DS41_PEERS` is a slow network |
| Shorter start, any number of Sparks | always on | checksums with the processor's own instructions, for the same files as before | the same |

Prose does not change with the copied and longer drafts. At temperature 1 the second drafts bring no clear gain. The reads from the SSD stay as they were on drives that do not suit them ([which](tuning.md#ds41_offload_aligned_reads)).

## Experts on the SSD

### Which experts stay in RAM

One and two Sparks · `DS41_TP2_AVG_CAP=auto`

The model has 40 layers with 384 routed experts each. On one Spark all of them take 259&nbsp;GiB on the SSD. With two, each Spark has half of every expert, together 129&nbsp;GiB. A directory decides per layer which of them stay in RAM (`DS41_TP2_AVG_CAP`, `DS41_TP2_CAP_PROFILE`). `DS41_TP2_AVG_CAP=auto` fills the memory that is free at boot and leaves 8.5&nbsp;GiB on one Spark and 9.5&nbsp;GiB on two for the KV cache, buffers and images. The launcher gives the engine a memory floor 512&nbsp;MiB above `DS41_MIN_FREE_MIB`, so the KV cache stops growing before the memory watchdog acts. With two Sparks, both keep the same experts, and the start checks that: `residency_digest` in the log is a checksum of this state.

Results do not depend on which experts are in RAM: hot and cold experts are added in the same order as if all were in RAM. The weights are the original ones, and a request gives the same output alone or next to others. The output is not expected to match that of another number of Sparks bit for bit, because each adds up a different number of partial sums.

### Reading a missing expert

One and two Sparks

Missing experts are read with `io_uring` and `O_DIRECT`, the first two weight matrices before the third, so that the GPU starts on the first part early. Demand reads go before all other reads. The page cache is not used, and the experts files are only read, never written.

### Compact experts

One and two Sparks

Packed scales make an expert 17.262 instead of 18&nbsp;MiB on one Spark and 8.629 instead of 9&nbsp;MiB on two, in RAM and on the SSD. The packer writes this form. The scale bytes are stored as one base byte per row plus small offsets, and the few rows that do not fit this form stay as they are. The kernels rebuild the original bytes. Both Sparks of a pair need the same form of the experts file. Same output bits.

### Read-ahead for the next layer

One Spark: `DS41_OFFLOAD_ROUTER_PRED=1` · two Sparks: `DS41_OFFLOAD_ROUTER_PRED=2`, `DS41_TP2_LOOKAHEAD_MAX=4` · on

While the GPU computes one layer, the SSD already reads experts that the next layer will probably need. A wrong guess costs a read and nothing else.

- **One Spark** asks the router of the next layer for up to 5 experts and reads all three weight matrices of each (`DS41_OFFLOAD_ROUTER_PRED_W2=1`): the first two of all guesses first, then the third, as soon as the drive is free. Each guess is corrected by how far the last ones for that layer were off in the same request (`DS41_OFFLOAD_ROUTER_PRED_LEARN=1`), except for the last layer. Tested alone (off against on, two starts each, same output), one chat went from 21.54 to 21.69&nbsp;tok/s over 30 prompts (+0.7%). A place for a guess takes 35&nbsp;MiB of memory.
- **Two Sparks** guess in two ways and read the first two matrices. A new prompt needs experts that no earlier request has read, and only the router finds those, up to 3 per layer. But it costs a small kernel per layer. So it guesses only while the last steps missed experts (more than 3 per step on average, until 1.5) and past requests had named less than 4% of them (until 8%). Otherwise past requests make the guess, up to 4 per layer, and only while guesses like it have been right often enough: they are free, and with a prompt that came again they named a third of the missing experts. A place for a guess takes 17&nbsp;MiB per Spark, a 4-bit copy of the routers 37&nbsp;MiB.

Two Sparks, one chat, 2,200&nbsp;MHz, temperature 0, the first 160 tokens of new prompts, against past requests alone. Four starts, both ways in turns inside each:

| Prompts | Past requests alone | With the router | Missing experts per step |
| :--- | ---: | ---: | ---: |
| Prose, 12 prompts | 42.0&nbsp;ms per step | 41.7&nbsp;ms (-0.7%) | 6.8 |
| Code, 6 prompts | 57.8&nbsp;ms per step | 56.9&nbsp;ms (-1.5%) | 20.1 |
| Agents, 6 prompts | 50.8&nbsp;ms per step | 50.5&nbsp;ms (-0.7%) | 12.7 |

Prompts that came again did not change measurably (prose -0.1%, code +0.1%): there the router guessed in only 17% of the steps. With four chats at once, new prompts took 0.5% less time and repeated ones did not change measurably (+0.2%). Same output bits.

## Which expert leaves RAM

### Experts that are used together

One and two Sparks · `DS41_TP2_EVICTION=corouted`, the rule before `corouted-next`

While the server runs, it learns which experts are used together and keeps those that go with the present text. `lfu` removes the expert used least of late. On two Sparks at 2,200&nbsp;MHz (temperature 0, five prompts of each kind, 300 generated tokens each) `corouted` decoded prose at 48.9 instead of 48.5&nbsp;tok/s, code at 61.8 instead of 61.0, and structured text at the same speed.

### Experts that come next

One and two Sparks · `DS41_TP2_EVICTION=corouted-next`, `DS41_TP2_CAP_PROFILE=routed` · on

The rule above learned from the step before. It now learns which experts come in the step after the present ones. The places in RAM are also shared between the layers by the reads they saved in recorded decode steps of my own prompts, none of them from a benchmark; `tools/fit_layer_budgets.cpp` derives that table again. Same output bits. An answer can take a decode step more or less, because the draft length follows the number of missing experts.

Measured at 2,200&nbsp;MHz and temperature 0, in tok/s. "Before" is `entropy` with `corouted`:

| Prompts | One Spark, before | One Spark, both | Two Sparks, before | Two Sparks, both |
| :--- | ---: | ---: | ---: | ---: |
| Ten prose prompts | 18.25 | 18.39 | 45.4 | 45.4 |
| Code | 20.2 | 20.6 | 71.4 | 72.1 |
| Structured text | 42.0 | 42.6 | | |
| 4 different chats together | 14.5 | 15.2 | | about 1&nbsp;% faster |
| 8 different chats together | 11.6 | 12.2 | 79.2 | 81.5 |
| Missing experts per decode step | | 4.4&nbsp;% fewer | | 6.7&nbsp;% fewer |

- One start with both and two without; for prose on one Spark two with both and four without.
- The chats on one Spark are the total with prompts included, on two Sparks the time in which all of them decode. From the first request to the last token, 8 chats on two Sparks were 1.1&nbsp;% faster.
- The 1&nbsp;% of 4 chats on two Sparks is inside the spread of the starts.

### Three changes together on one Spark

One Spark · `corouted`, early copies and read-ahead of all three matrices

`corouted`, the early copies and the read-ahead do not change the output. Averages of six prompts of each kind on one Spark at 2,200&nbsp;MHz, 300 generated tokens each. "Before" is `DS41_TP2_EVICTION=lfu`, `DS41_TP2_EARLY_PROMOTE=0` and `DS41_OFFLOAD_ROUTER_PRED_W2=0`:

| Prompts | Before | `corouted` | All three |
| :--- | ---: | ---: | ---: |
| Prose | 16.4&nbsp;tok/s | 17.6&nbsp;tok/s | 17.9&nbsp;tok/s |
| Code | 16.6&nbsp;tok/s | 18.1&nbsp;tok/s | 18.4&nbsp;tok/s |
| Changing topics | 14.9&nbsp;tok/s | 15.7&nbsp;tok/s | 16.2&nbsp;tok/s |

At temperature 0, all three together against "Before" on the same Spark, three prompts of each kind, 700 generated tokens or fewer each: prose 15.2 to 16.4, code 15.4 to 16.7, structured text 30.9 to 32.6&nbsp;tok/s. The answers were identical.

## Decode steps

### Faster decode steps

One and two Sparks · `DS41_TP2_DECODE_STREAM=1` · on

A decode step reads the experts in RAM straight into GPU registers, in address order and all three weight matrices in one kernel, instead of staging them in shared memory. The answers were identical with and without it. Averages of six prompts of each kind at 2,200&nbsp;MHz, temperature 0, 300 generated tokens each:

| Prompts | Two Sparks, off | Two Sparks, on | One Spark, off | One Spark, on |
| :--- | ---: | ---: | ---: | ---: |
| Prose | 41.9&nbsp;tok/s | 46.2&nbsp;tok/s | 17.0&nbsp;tok/s | 17.6&nbsp;tok/s |
| Code | 50.9&nbsp;tok/s | 56.3&nbsp;tok/s | 16.9&nbsp;tok/s | 17.4&nbsp;tok/s |
| Structured text | 75.5&nbsp;tok/s | 84.5&nbsp;tok/s | 30.6&nbsp;tok/s | 31.9&nbsp;tok/s |

### Copies while the model runs on

One and two Sparks · `DS41_TP2_PROMO_STREAM=1`, `DS41_TP2_COLD_BESIDE=1`; two Sparks: `DS41_TP2_COMBINE_TX=1` · on

Missing experts are copied to their places in RAM while the model already runs on, they are computed beside the ones in RAM, and the sum of a layer goes straight into the send buffer. In eight starts of two Sparks at 2,200&nbsp;MHz and temperature 0, each switch on in four of them, the late copies made 4 and 8 chats together about 1.5% faster. For one chat each of the three gave 0.2 to 0.4% on code and structured text; on prose the gain was within the scatter. Same output bits. On one Spark the late copies and the missing experts beside the ones in RAM are on as well: with `DS41_OFFLOAD_DOORBELL_FIRST=1` already on, a decode step of ten prose prompts took 104.9 instead of 105.5&nbsp;ms at 2,200&nbsp;MHz and temperature 0 (one start each).

### Copies of missing experts

One and two Sparks

The kernel that waits for the SSD reads the copy orders once and puts them into GPU memory for all blocks of the copy, so that these do not read them from CPU memory one after the other. A copy uses 32 blocks. The copied bytes are the same.

### Experts that stay where they were read

One Spark · `DS41_TP1_ROTATE_SLOTS=8` · on

Eight places per layer lie in memory that the SSD can write. A new expert stays where it was read, and an older one that is not needed moves out of its way while the GPU waits for the SSD. Tested alone (off against on, two starts each, same output), one chat went from 21.62 to 21.80&nbsp;tok/s over 30 prompts (+0.9%). It needs compact expert files and no limit for locked memory (`ulimit -l`: `unlimited`). If something is missing, the start says so and experts are copied to their places as before. `0` switches it off.

### Early copies

One Spark · `DS41_TP2_EARLY_PROMOTE=1` · on

The first two weight matrices of a missing expert are copied to their place in RAM while the GPU still waits for the third.

### The SSD is asked first

One Spark · `DS41_OFFLOAD_DOORBELL_FIRST=1` · on

In a decode step, a layer asks for its missing experts before its shared expert runs, not after, so they arrive earlier. For one chat at 2,200&nbsp;MHz and temperature 0, a decode step of ten prose prompts took 105.5 instead of 107.0&nbsp;ms (one start with it between two without it). Same output bits. On two Sparks this made no difference for prose, so it is off there.

### More weights loaded beside the attention

Two Sparks · `DS41_ATTN_L2PF_MB=12`, `DS41_ATTN_L2PF_CTAS=4`, `DS41_ATTN_L2PF_LATE_JOIN=1` · on

While a decode step computes attention, memory is mostly idle. In that time the GPU now loads the first 12&nbsp;MiB of the weights it needs next into its L2 cache instead of 2&nbsp;MiB. With one chat at 2,200&nbsp;MHz and temperature 0, ten prose prompts went from 43.6 to 44.3&nbsp;tok/s (+1.7%) and four code prompts from 61.6 to 62.4&nbsp;tok/s (+1.3%). One answer behind a prompt of 60K tokens was 1.8% faster, one behind 119K tokens 2.6%. That is one start with the new setting between two with the old one, which gave the same prose speed within 0.1%. With 8 chats it changes nothing measurable, because most of their steps have more than 12 rows, and there this prefetch is off. Same output bits. Four Sparks load 12&nbsp;MiB too: +1.2% with one chat ([details](tuning.md#ds41_attn_l2pf_mb)). One and three keep 2&nbsp;MiB.

One Spark · `DS41_ATTN_L2PF_LATE_JOIN=1` · on

The next part of the attention no longer waits for these 2&nbsp;MiB. With one chat at 2,200&nbsp;MHz and temperature 0, a decode step of ten prose prompts took 94.5 instead of 95.4&nbsp;ms, and one of six code prompts 154.4 instead of 155.0&nbsp;ms (two starts each). Same output bits.

### More chats at once

Two Sparks · `DS41_TP2_PREFILL_BANK_SLOTS=48` · on

While no prompt is read, decoding uses the places of the two prefill banks for missing experts. With 48 places per bank, a step of up to 39 rows stays on the fast path, with 8 only one of up to 13. On two Sparks at 2,200&nbsp;MHz, one start per setting, 8 chats together went from 129.9 to 152.9&nbsp;tok/s. One to four chats changed little. The 720&nbsp;MiB per Spark come out of the memory for experts, and the first token of a prompt of 2K to 8K tokens comes about 40&nbsp;ms later. With a number in `DS41_TP2_AVG_CAP`, or with less than 48&nbsp;GiB free on one of the Sparks, the default is 8. Same output bits.

## Drafts

### How the draft length is chosen

One and two Sparks

Draft length follows the number of missing experts (`DS41_TP2_DYNAMIC_K`, `DS41_TP2_KNAPSACK_K`), and unlikely drafts are dropped before the first layer (`DS41_TP2_DEAD_ROWS_TAU`). After 15 steps without a draft, one step tries again, so that drafting cannot stay off by mistake. On two Sparks a single request with a temperature above 0 can draft up to eight tokens when its drafts hold (`DS41_TP2_C1_PLANNER_DEPTH=1`). Compared with five, that measured 0.5 to 2% faster for prose and code and 7 to 9% faster for structured text, with the same output. At temperature 0 structured text was 17% slower with it, so it does not apply there. On one Spark it made no difference and is off. At temperature 0 a single request has a rule of its own (`DS41_GREEDY_LONG_DRAFTS=1`): after a step whose first four drafts held, it drafts up to eight tokens, on one Spark seven, and checks those after the fifth only if they are worth their time. With one active request, the engine can also drop the last drafts in the middle of a pass when the experts they need cost too many reads ("cold shield", `DS41_TP2_COLD_SHIELD=1`). The output stays the same. This is opt-in, because it did not make decoding faster.

Two settings for this are only here:

- `DS41_TP2_DEAD_ROWS_TAU` (adaptive): a late draft is dropped when its probability of being used is below 0.20, or below a higher value when many experts are missing. A number from `0` to `0.99` fixes the limit, and `0` keeps all drafts. With one active request the limit applies only if you set a number, because the plan with `DS41_STREAM_PRICES` already weighs every draft. Without that plan (`DS41_STREAM_PRICES=0`, or with a temperature above 0 `DS41_SAMPLED_STREAM_PLAN=0`) it applies as well.
- `DS41_TP2_DK_MIN_K` (`0`): the shortest draft with one or two active requests. `0` lets the engine skip drafts when they do not pay.

### Draft length for one request

One and two Sparks · `DS41_STREAM_PRICES=1`, `DS41_SAMPLED_STREAM_PLAN=1` · on

The engine decides how many drafts to check from step times measured with one request. The older estimate made a further draft look too cheap. Measured at 2,200&nbsp;MHz and temperature 0 with own prompts, 300 generated tokens each: ten prose prompts went from 17.7 to 17.9&nbsp;tok/s on one Spark (1.4%) and from 42.8 to 43.5&nbsp;tok/s on two (1.6%, average of two starts each). Code stayed at 17.6&nbsp;tok/s on one Spark. On two Sparks code was slower, by 0.3% and 1.8% in the two pairs of starts. Structured text got the same drafts as before in that test. The answers were identical. Several requests at once keep the older estimate.

With a temperature above 0 the step times alone gained nothing. Together with a better estimate of each draft (`DS41_SAMPLED_STREAM_PLAN=1`) prose got 2.0% faster on one Spark and 1.5% on two. The plan also corrects how often the second candidate of the draft model is right (`DS41_SAMPLED_SIBLING=1`), which made prose 2.4% faster on one Spark and 2.3% on two at temperature 0.7. At temperature 1 one Spark showed no clear difference, and two Sparks use the correction only below 0.95.

### Longer copies

Two Sparks · `DS41_C1_PLD_MAX_K=8` · on

An answer that copies a long passage of the conversation takes up to eight tokens per step from it instead of five, as long as every token of the last copy held. This is for text that is copied word for word; `DS41_EDIT_COPY`, also on with two Sparks, copies with changes. One request, temperature 0: a source file with one name changed 88.5 → 102.7&nbsp;tok/s, a text quoted word for word 65.1 → 66.7&nbsp;tok/s, a list as JSON records unchanged (101.1 → 100.5&nbsp;tok/s). At temperature 1: 88.0 → 100.1, 67.5 → 70.2 and 107.3 → 107.2&nbsp;tok/s. Two runs each. The output is the same. On one Spark the file gained 4% and the JSON records lost 2%, so it is off there.

### Faster draft model

One Spark · `DS41_TP1_DSPARK_FAST_MOE=1`, `DS41_DSPARK_MK_L2_KEEP_MIB=20` · on

The draft model runs its experts with the kernels that two to four Sparks already use, and 20&nbsp;MiB of its Markov table stay in the L2 cache from one draft token to the next. Drafts and output have the same bits. In twelve server starts, half of them with both switches on, structured text decoded 0.4 % faster; prose and code gained 1.1 and 0.5 %, which is within the scatter of that test.

### Half of the draft model's experts on the SSD

One Spark · `DS41_TP1_DSPARK_EXPERT_CACHE=50` · on

The draft model has 384 experts of its own. Half of them stay in RAM, and the freed 3.4&nbsp;GB hold 188 more experts of the main model (132 instead of 127 per layer). When a draft needs an expert that is not in RAM, the GPU waits until it has been read and its checksum matched; none is left out, so the output has the same bits. In the test below that happened 265 times, for 3.6&nbsp;ms on average. Three server starts at 2,200&nbsp;MHz, temperature 0:

| Prompts | Off | On | Off again |
| :--- | ---: | ---: | ---: |
| Ten prose prompts, 200 tokens each | 18.83&nbsp;tok/s | 19.08&nbsp;tok/s | 18.81&nbsp;tok/s |
| Six code prompts, 150 tokens each | 21.04&nbsp;tok/s | 21.60&nbsp;tok/s | 21.03&nbsp;tok/s |
| Four structured prompts, 200 tokens each | 22.94&nbsp;tok/s | 23.38&nbsp;tok/s | not run |
| Eight chats at once, 80 tokens each, one run | 29.34&nbsp;tok/s | 29.56&nbsp;tok/s | not run |

At temperature 1.0, also with 2,200&nbsp;MHz, eight chats at once gained more. This is one server start per setting, and all 24 texts were the same. The speeds are for all eight chats together:

| Eight chats at once | Off | On |
| :--- | ---: | ---: |
| Prose, 400 tokens each, first round | 29.5&nbsp;tok/s | 30.8&nbsp;tok/s |
| Prose, 400 tokens each, second round | 30.5&nbsp;tok/s | 32.0&nbsp;tok/s |
| Eight other topics, 300 tokens each | 20.3&nbsp;tok/s | 21.4&nbsp;tok/s |

With the setting on, 86 draft experts were read from the SSD in 50 waits of 4.6&nbsp;ms on average.

## Memory for experts

### More memory for experts

One and two Sparks

- The draft model uses the LM head of the main model instead of a copy of its own, which saves 562&nbsp;MiB on one Spark and 281&nbsp;MiB per Spark on two (`DS41_DSPARK_HEAD_G16`, `DS41_DSPARK_HEAD_BF16_REFINE`). Both are opt-in with three and four Sparks.
- 1,968&nbsp;MiB of display memory outside Linux RAM on a Spark without a desktop session (`DS41_GB10_DISPLAY_CARVEOUT=1`). Without it the engine starts as usual.
- The work buffers of prefill are only as large as one or two Sparks need (`DS41_SCRATCH_FIT=1`, on), and the memory that this frees holds more experts. On one Spark the buffers are 1,008&nbsp;MiB smaller with 16K chunks, and about 70 more experts stay in memory, also while a prompt is read. Same output bits.
- Vision weights are loaded when an image arrives and dropped after 60&nbsp;s (`DS41_TP2_VISION_OFFLOAD=1`, `DS41_VISION_IDLE_UNLOAD_SEC`).
- `embed.weight` stays on the SSD with 16,384 rows in RAM, which frees 1,102.5&nbsp;MiB (`DS41_OFFLOAD_EMBED=1`, on).
- Four large matrices of each layer stay in memory only packed, about 11% smaller ([`DS41_DENSE_ONE_COPY=1`](tuning.md#ds41_dense_one_copy), on).
- With two Sparks, each loads only its own half of the attention matrices of the decoder layers, which frees 1,288&nbsp;MiB per Spark (`DS41_SHARD_ATTN_DECODER=1`, on).

### Experts in the prefill workspace

One and two Sparks · `DS41_TP2_WS_LOAN=1` · on

The buffers of a prefill chunk are idle while the server decodes, so they hold more experts then, with no more memory: about 215 on one Spark, where a chunk has up to 16,384 tokens, and 446 per Spark on two, where it has up to 18,432 (389 with `DS41_PREFILL_LONG_ROWS=0`). A pass with more than 640 new tokens takes them back first, in about 50&nbsp;ms, and the most used experts stay. Same output bits.

### Memory pages for later

One and two Sparks · `DS41_TP2_HOLD_MIB=1024` · on

The GPU driver asks Linux for memory in pages of 2&nbsp;MiB. When free memory is cut into smaller pieces, Linux has to compact it first, and requests wait. The server now sets the pages it needs later aside while it starts. On one Spark with a forced shortage of such pages, the first image after a start took 6.7 instead of 57.8&nbsp;s (one run each). Two Sparks set the pages aside in the same way; the effect of a shortage was not measured there. [Long pauses](running.md#long-pauses) explains the signs.

### Engram cache

One and two Sparks · `DS41_ENGRAM_CACHE_MIB=384`

The [Engram tables](architecture.md) are read from the SSD in every topology. The cache for them is small here, 384&nbsp;MiB per Spark or less. It gets smaller if less than `DS41_ENGRAM_SAFETY_FLOOR_MIB` (`3072`) or `DS41_MIN_FREE_MIB` + 512 would stay free; the higher one counts. The log shows the final size.

### Memory for long conversations

One and two Sparks · `DS41_MAX_MODEL_LEN=1048576` · `DS41_KV_TOKENS=4194304`

One request may have 1M tokens, and all requests together 4M. The second number is address space: the server takes the memory when it needs it, and stops where less than 3.5&nbsp;GiB would stay free (`DS41_MIN_FREE_MIB` + 512). Then the oldest finished conversations leave. In a test, about 2.5M tokens fitted at once on one Spark and 3.8M on two. Every Spark holds a full copy.

| Prompt of 854K tokens | Two Sparks | One Spark |
| :--- | ---: | ---: |
| First token after | 110&nbsp;s | 188&nbsp;s |
| Cold prefill | 7,752&nbsp;tok/s | 4,537&nbsp;tok/s |

With the memory full, images, short chats and eight prompts of 98K tokens at once were answered correctly, and the output afterwards had the same hashes as before.

## Prompts on one and two Sparks

### Prefill in waves

One and two Sparks

For each chunk, a layer reads only the missing experts that the chunk uses, each of them once, in waves, and computes one wave while the next is read. Chunks of 4,096 tokens and more use the tensor-core kernels (`DS41_TP2_PREFILL_TMA=1`), on two Sparks those of 768 tokens and more (`DS41_TP2_PREFILL_TMA_ROWS=768`). That brought the first token of prompts of 1K to 3K tokens about 1% earlier than with 4,096 (11 of 12 prompts, same output). On two Sparks, chunks of 10,240 tokens and more also compute the first two matrices of the experts in the pipelined kernel of v0.14.0 (`DS41_TP2_PREFILL_PIPE=1`): 128K tokens of repeated text, which need almost no reads, went through about 2.5% faster, and ordinary text of 8K to 64K tokens showed no difference. The experts a prompt uses most stay in RAM for the answer (`DS41_TP2_PREFILL_SEED=1`). Several short prompts can share one pass (`DS41_PACKED_SHORT_PREFILL=1`). On two Sparks a wave has up to 40 experts. A long prompt therefore costs far fewer reads per token than decoding.

### Experts as one stream

One and two Sparks · `DS41_PREFILL_STREAM=1` · on

While the GPU computes a prompt, the SSD keeps reading. The experts of a layer go to the GPU as they arrive, and those that the next layer will probably need, according to its router on a sample of the rows, are read before that layer starts. Same output bits. Time to the first token of ordinary text (code and documentation), averages of the prompts of each size:

| Prompt | One Spark, off | One Spark, on | Two Sparks, off | Two Sparks, on |
| :--- | ---: | ---: | ---: | ---: |
| 15,000 to 18,000 tokens | 17.7&nbsp;s | 15.2&nbsp;s | 5.3&nbsp;s | 3.7&nbsp;s |
| 8,000 to 11,000 tokens | 13.6&nbsp;s | 12.4&nbsp;s | 3.8&nbsp;s | 2.7&nbsp;s |
| About 2,000 tokens | 10.7&nbsp;s | 10.1&nbsp;s | 2.8&nbsp;s | 1.9&nbsp;s |
| 1,000 to 1,400 tokens | 9.8&nbsp;s | 9.4&nbsp;s | 2.3&nbsp;s | 1.7&nbsp;s |

### Ordinary text as a prompt

`sparkDash` sends synthetic prompts, which need fewer experts from the SSD than ordinary text. Tokens divided by the time to the first token, v0.19.0, my own script, two runs each:

| Prompt | 32K | 64K | 128K |
| :--- | ---: | ---: | ---: |
| One Spark, ordinary text | 2,365 | 3,570 | 4,010 |
| One Spark, `sparkDash` | 4,732 | 5,088 | 5,279 |
| Two Sparks, ordinary text | 6,441 | 7,032 | 7,326 |
| Two Sparks, `sparkDash` | 8,586 | 9,064 | 9,256 |

## Prompts on two Sparks

### One pass of the last expert matrix per layer

Two Sparks · `DS41_TP2_PREFILL_ONE_W2=1`, `DS41_TP2_PREFILL_W2_HINTS=1` · on

In chunks of 12,288 tokens and more, the engine runs the first two matrices of the experts in waves as they arrive, and then the third matrix once for all experts of the layer. Its output is made in column bands that stay in the L2 cache, and the half of the other Spark goes straight into the send buffer. If a layer lacks the memory for this, that Spark computes it as before. The pass also tells the L2 cache which data nobody reads again (`DS41_TP2_PREFILL_W2_HINTS=1`, on). Same output bits. Time to the first token at 2,200&nbsp;MHz, averages of one to three starts with both off and with both on:

| Prompt | Off | On | |
| :--- | ---: | ---: | ---: |
| New text, 12K | 2.68&nbsp;s | 2.64&nbsp;s | -1.4% |
| New text, 16K | 3.10&nbsp;s | 2.98&nbsp;s | -3.7% |
| New text, 32K | 5.39&nbsp;s | 5.18&nbsp;s | -4.0% |
| Repeated benchmark prompt, 32K | 4.55&nbsp;s | 4.21&nbsp;s | -7.4% |
| Repeated benchmark prompt, 128K | 15.70&nbsp;s | 14.50&nbsp;s | -7.6% |

Shorter prompts take the path of before. New text of 8K to 11K tokens took 0.2 to 0.7% longer with the pass, although a repeated 8K prompt would gain about 7%.

### That pass in two halves of the rows

Two Sparks · `DS41_PREFILL_W2_GROUP=1` · on

The pass above reads the activations of all rows once per band of output columns, because only a narrow band fits into the L2 cache. With half the rows a band can be twice as wide, so the activations are read half as often. The price is that an expert with rows in both halves is read twice. So the rows are sorted first, and most rare experts then have all their rows in one half. A layer where this would not pay runs as before, and so does a prompt chunk that can pause for a running answer. Same output bits. First token in two starts with and two without it at 2,200&nbsp;MHz, median of two or three prompts per start:

| Prompt | Off | On | |
| :--- | ---: | ---: | ---: |
| English text, 16K | 2.99&nbsp;s | 2.88&nbsp;s | -3.5% |
| English text, 32K | 5.06&nbsp;s | 5.01&nbsp;s | -0.9% |
| English text, 128K | 17.72&nbsp;s | 16.95&nbsp;s | -4.3% |
| Source code, 16K | 2.85&nbsp;s | 2.76&nbsp;s | -3.3% |
| Source code, 32K | 5.05&nbsp;s | 4.84&nbsp;s | -4.3% |
| Source code, 128K | 17.98&nbsp;s | 17.06&nbsp;s | -5.1% |

The gain depends on the text: of the three English prompts of 32K, one came 4% earlier and the other two 0 to 1.5%. The longest pause of a running answer next to a new prompt did not change.

### Prompt rows shared between two Sparks

Two Sparks · `DS41_ENC_CQSP64=1` · on

In the first 20 layers each Spark computes the attention of its own half of the prompt rows with all 64 heads, so less data crosses the cable. Same output bits. Measured on two Sparks at 2,200&nbsp;MHz:

| Prompt | Off | On |
| :--- | ---: | ---: |
| Repeated benchmark prompt, 8K | 3,792&nbsp;tok/s | 4,041&nbsp;tok/s |
| Repeated benchmark prompt, 32K | 6,089&nbsp;tok/s | 6,898&nbsp;tok/s |
| Repeated benchmark prompt, 128K | 6,964&nbsp;tok/s | 8,028&nbsp;tok/s |
| Ordinary text, 31,470 tokens | 3,847&nbsp;tok/s | 4,156&nbsp;tok/s |

### No work for prompt tokens that nothing reads

Two Sparks · `DS41_CED_TAIL_ROWS=7` · on

In the second half of the model, each layer needs fewer tokens of a prompt than the one before. The experts now leave out those that no later layer reads, and the two Sparks no longer send them to each other. Same output bits. In eight starts at 2,200&nbsp;MHz, four of them with the setting, the first token of source code came 2.8% earlier at 8K tokens, 1.6% at 32K and 1.0% at 64K. Repeated text and decoding did not change. On one Spark it was not measured and is off.

### Even prompt chunks

Two Sparks · `DS41_PREFILL_EVEN_ROWS=10240` · on

A prompt that would end in a short chunk is cut into even ones, for example 24K tokens into 12K + 12K instead of 16K + 8K, with the same output bits; with a last chunk of 2K to 7K tokens the time to the first token fell by 4 to 6 %, for example from 6.45 to 6.09&nbsp;s at 34,817 tokens and from 4.81 to 4.59&nbsp;s at 23,599. Both were measured without the longer chunks below (`DS41_PREFILL_LONG_ROWS=0`); a prompt of 34,817 tokens that runs alone now takes those.

### One chunk less

Two Sparks · `DS41_PREFILL_LONG_ROWS=18432` · on

Every chunk of a prompt reads the experts again. If up to three chunks of up to 18,432 instead of 16,384 tokens at the end of a prompt save a chunk, a prompt that runs alone takes them, for example 16K + 18K for 34K tokens instead of three chunks. Same output bits. Measured at 2,200&nbsp;MHz, seconds to the first token:

| New tokens | `0` | `18432` | |
| ---: | ---: | ---: | ---: |
| 17,000 | 4.34 | 3.25 | -25% |
| 32,000 | 5.36 | 5.37 | same |
| 36,500 | 6.35 | 5.79 | -9% |

Two starts each, new prompts; `0` is off. Measured before the longer chunks moved to the end of the prompt; these three lengths are cut as before. Lengths that need as many chunks as before do not change, for example 13K, 32K, 65K and 130K. Longer prompts gain less, because one chunk is a smaller part of them.

The cost: a request that arrives while such a chunk runs waits for its end, on average over all moments up to 0.3&nbsp;s longer than before. As soon as another request is there, the next chunk has the usual size again. The larger buffers take the place of about 50 of 10,965 experts per Spark. Answers did not get measurably slower: prose +0.2%, code +0.1%, and two starts with the same setting differ by up to 0.4%.

## Prompts on one Spark

### Shared reads for long prompts

One Spark · `DS41_TP1_LAYER_MAJOR=1` · on

Up to four chunks of one prompt go through the first 20 layers together and read the missing experts of each layer once, so a 64K prompt reads those of these layers once instead of four times. A longer prompt gets as few reads as possible, each for about the same number of chunks: 128K is read as 4 + 4 chunks, 80K as 3 + 2. Same output as chunk by chunk. Prompts of one chunk (16,384 tokens) run as before. Measured on one Spark:

| Prompt | Chunk by chunk | Shared reads |
| :--- | ---: | ---: |
| Repeated benchmark prompt, 32K | 2,049&nbsp;tok/s | 2,395&nbsp;tok/s |
| Repeated benchmark prompt, 64K | 3,102&nbsp;tok/s | 3,442&nbsp;tok/s |
| Repeated benchmark prompt, 128K | 3,692&nbsp;tok/s | 3,864&nbsp;tok/s |
| Ordinary text, 31,470 tokens | 1,259&nbsp;tok/s | 1,561&nbsp;tok/s |

A short last chunk of 2 to 2,541 tokens goes along with up to four full chunks and shares the reads of all 40 layers (`DS41_TP1_LAYER_MAJOR_TAIL=1`, on with one Spark). In a longer prompt it goes along with the last two to four: seven full chunks and a short one are read as 4 chunks, then 3 and the short one. A last chunk of a single token runs alone. Time to the first token with ordinary text, one run each: 13.0 to 13.4&nbsp;s instead of 18.1 to 20.5&nbsp;s at 17,000 to 18,900 tokens, and 15.9 to 17.2&nbsp;s instead of 21.1 to 22.7&nbsp;s at 33,384 to 34,000 tokens.

### One pass of the matrix kernels for several chunks

One Spark · `DS41_PREFILL_JOIN_CHUNKS=1` · on

Chunks that share their reads now also share the matrix kernels, so the GPU reads the weights of an expert once and not once per chunk. Same output bits. Whole requests with ordinary text on one Spark at 2,200&nbsp;MHz, "off" measured before and after "on", both without the next setting:

| Prompt | Off | On |
| :--- | ---: | ---: |
| 34,956 tokens | 17.8&nbsp;s | 16.6&nbsp;s |
| 69,266 tokens | 31.8&nbsp;s | 29.9&nbsp;s |
| 123,898 tokens | 45.3&nbsp;s | 41.7&nbsp;s |

### Experts from the SSD copied to GPU memory

One Spark · `DS41_PREFILL_COPY_COLD=1` · on

The GPU cannot cache the memory that the drive fills. When several chunks go through the model together, up to 16 experts at a time that many of their tokens use are therefore copied to GPU memory first. The places are borrowed from the experts of decoding for that time, so it needs no more memory. Same output bits. No copies are made while an answer is running, and two to four Sparks ignore the setting. Time to the first token of ordinary text on one Spark at 2,200&nbsp;MHz, two cold prompts after each start:

| Prompt | Off | On |
| :--- | ---: | ---: |
| 65,274 tokens | 26.4 and 23.7&nbsp;s | 21.0 and 20.4&nbsp;s |
| 130,810 tokens | 43.6 and 40.2&nbsp;s | 36.4 and 36.4&nbsp;s |

### A new chat makes room first

One Spark · `DS41_TP2_NEW_CHAT=1` · on

Each pass over the prompt of a new chat keeps up to 16 of its experts per layer in RAM, and others have to go. Normally an expert stays longer if the last answer used it often. With the switch that no longer counts; experts that are often used together with those of the new prompt stay longer instead. It applies to a prompt that is read from its first token while no other request runs. Same output bits. Two orders at 2,200&nbsp;MHz, temperature 0, 5,320 experts in RAM, short prompts:

| Answer | Answers per setting | Missing experts per answer | Time saved per answer |
| :--- | ---: | ---: | ---: |
| Prose, 140 tokens | 48 | 66 fewer | 66&nbsp;ms (47 to 85) |
| Code, 110 tokens | 16 | 109 fewer | 136&nbsp;ms (102 to 168) |
| Second question of a short chat | 16 | 36 fewer | 39&nbsp;ms (2 to 79) |

The time is the number of missing experts times what one costs, 1.0&nbsp;ms on prose and 1.2&nbsp;ms on code in the same runs. The measured times agree: 67 and 136&nbsp;ms. The first token of an answer comes as before. Most of the gain falls on the first 30 steps, so long answers do not gain more. A second question that continues a cached prompt keeps the older rule.

### Faster attention and layer steps

One Spark · `DS41_ENC_CQSP64=1`, `DS41_PREFILL_DENSE_PERSIST=60`, `DS41_PREFILL_MHC_W1=15` · on

In twelve starts at 2,200&nbsp;MHz, each switch on in six of them, prefill of 128K tokens of repeated text got 3.5, 5.1 and 2.9% faster (uncertainty 0.5 points) and of 64K tokens of ordinary text 2.1, 3.1 and 1.7% (uncertainty 2.2 points), prompts of 8K and decoding did not change, and the output has the same bits.

### Engram rows read between the experts

One Spark · `DS41_TP1_ENGRAM_IDLE=4` · on

Four readers fetch the Engram rows of layer 14 of a prompt while the SSD has no expert to read, with the same output bits; 65,274 tokens of ordinary text have their first token after 22.9 instead of 23.3&nbsp;s.

## Conversations and several requests

### Short follow-up messages

One Spark · `DS41_PREFIX_MICRO_CONT=1` · on

A text message of 1 to 1,024 new tokens continues from the end of the cached prompt, as on two to four Sparks. In 22 conversations of 1K to 48K tokens the first token came after 2.0 to 4.8&nbsp;s (2,200&nbsp;MHz), and after 4.8 to 18.8&nbsp;s without the cache. A replay of the last 5,000 tokens or so, which this avoids, took 6.9 to 7.5&nbsp;s. Answers and engine state were the same as after a cold prefill. For that, one Spark no longer joins layers 19 and 20 in cold prompts of about 1,000 to 2,500 tokens. One Spark now stores a conversation in the same bytes no matter how it was split into messages. On two Sparks the numbers and the answers are the same too, but the bytes in the KV cache can differ, because the same number can be stored in more than one form.

### Experts of short prompts

One Spark · `DS41_TP2_PREFILL_SEED_ROWS=1`, `DS41_TP2_IDLE_LOAD=1` · on

The experts that a prompt of fewer than 128 new tokens reads from the SSD now stay in RAM for its answer, as those of longer prompts do. One second after the last answer, the server also reads up to 16 experts per layer that recent short prompts had in common, about 12&nbsp;GB once per pause, in 1.2&nbsp;s, so that the next new conversation reads fewer. A new request waits only for the piece that is being read, about 15&nbsp;ms. Same output bits. Measured on one Spark at 2,200&nbsp;MHz, two starts without the two settings and one with both, 32 of 32 texts the same:

| Time to the first token | Off | On |
| :--- | ---: | ---: |
| New prompt of 28 tokens (5 prompts) | 1.36&nbsp;s | 0.86&nbsp;s |
| New prompt of 160 tokens (5) | 4.64&nbsp;s | 4.06&nbsp;s |
| New prompt of 500 tokens (3) | 8.42&nbsp;s | 8.11&nbsp;s |
| Follow-up message (2) | 4.76&nbsp;s | 3.72&nbsp;s |
| Eight chats at once | 6.99&nbsp;s | 6.01&nbsp;s |

Prompts of 2,000 tokens did not change. The eight chats decoded at 2.11 instead of 2.02&nbsp;tok/s each, and the last answer was done after 17.3 instead of 18.8&nbsp;s. This was measured with the older rule for keeping experts (`corouted` and `entropy`). With the present rule it works the same way, but it was not measured on its own.

### Shared beginnings of conversations

One and two Sparks · `DS41_PREFIX_SPLIT=1` · opt-in

New conversations often begin with the same system prompt and tools. When the second one with such a beginning arrives, the engine computes the beginning (512 tokens or more) once on its own and keeps it. This conversation and all later ones then compute only their own part. Same output bits. Measured on two Sparks at 2,200&nbsp;MHz (one start), first token of the third conversation: with a question of about 5 tokens, 0.1 instead of 1.0&nbsp;s behind 600 shared tokens and 0.1 instead of 4.3&nbsp;s behind 20,000; with a question of about 400 tokens, 1.0 to 1.2 instead of 1.4 to 1.6&nbsp;s and 1.0 instead of 4.0&nbsp;s. The second conversation pays for it with about 0.4&nbsp;s. The rule that decides when a beginning is made changed after this. The present rule, prompts with pictures and a running answer beside it have not been tested on two Sparks. One Spark has [its own table](tuning.md#shared-beginnings-of-new-conversations-one-spark). There, several agents that start at about the same time can be slower with it, so it is opt-in.

### No reuse of a cached prefix that costs time

One Spark · `DS41_PREFIX_PASS_COST=1` · on

The first chunk behind a cached prefix cannot share its reads with other chunks. So a small reuse could take longer than a cold prefill: 16.9 instead of 13.4&nbsp;s for 20.9K tokens with 13.8K of them cached, and 46 instead of 14.6&nbsp;s for four prompts of 6K tokens at once (one Spark, 2,200&nbsp;MHz, without this setting). The engine now compares both, and computes the whole prompt if the reuse saves less than about a second. The usage then reports 0 cached tokens. Same output bits.

### Answers keep moving next to long prompts

One Spark · `DS41_DECODE_SHARE=33` · on

While prompts are being read, running answers get a third of the time, and prefill stops between two layers after about 5&nbsp;s. Before, one decode step ran after each piece of prefill. Same output bits, and nothing changes while no answer runs. Prompts take longer in return. `DS41_DECODE_SHARE=0` brings the old order back. [How it works, and all numbers](tuning.md#answers-next-to-long-prompts-one-spark).

### Several long prompts at once

One Spark · `DS41_PREFILL_SHARED=4` · on

Up to four waiting prompts of more than 1,024 tokens go through the model together and share their reads from the SSD. Same output as one after the other. All prompts of a group get their first token together. One run each at 2,200&nbsp;MHz:

| One Spark | One after the other | Together |
| :--- | ---: | ---: |
| Four prompts of 16K at once, last first token | 50.9&nbsp;s | 34.8&nbsp;s |
| Four prompts of 16K at once, mean first token | 31.6&nbsp;s | 29.2&nbsp;s |
| Prompts of 3K, 16K, 8K and 16K at once, last first token | 48.3&nbsp;s | 31.9&nbsp;s |
| Staggered C4 lane, wall time | 97.0&nbsp;s | 90.8&nbsp;s |
| Staggered C4 lane, longest pause of an answer | 8.5&nbsp;s | 4.7&nbsp;s |

The first of several prompts starts alone when the engine was idle: four different 16K prompts sent at once had their first token after 13, 35, 35 and 35&nbsp;s, and one after the other after 12, 25, 38 and 51&nbsp;s. A short prompt waits for the long ones of its group: 2,844 tokens took 22 instead of 10&nbsp;s when they started together with three longer prompts.

## Launcher, packer, tools and tests

The number of `DS41_HOSTS` selects the topology. A single host that is the local machine starts without SSH. New examples: `scripts/cluster1.conf.example` and `scripts/cluster2.conf.example`. For one and two Sparks, `pack/pack_model_1214.py` writes the routed experts to a file of their own, `rank<r>.experts.bin`, in the new `DS41EXPB` format. The launcher checks that file before a start. It also warns when `cluster.conf` still points to v0.17 or v0.18 files, and when Linux reports less free memory than there is, because `DS41_TP2_AVG_CAP=auto` then keeps fewer experts in RAM (`vm.watermark_boost_factor`, [what to do](tp1.md#if-the-start-fails)).

- **Tools:** `scripts/fleet-doctor.py` checks a node and its pack before a start, `scripts/memguard.sh` is a memory watchdog for use without the launcher, and `scripts/seccomp-io-uring.json` allows `io_uring` in a Docker container.
- **Tests:** `make test-tp1` and `make test-tp2` run the host tests of the new modes. `make test-tp2-shard-oracle-gpu`, `make test-tp2-prefill-waves-gpu`, `make test-tp2-early-promote-gpu` and `make test-offload-router-pred-gpu` run on one Spark without a pack.

### A warning about the watermark boost

One and two Sparks · `WARNING:` with `watermark boost` or `vm.watermark_boost_factor`

The start goes on. When memory is fragmented, Linux can report up to 1.3&nbsp;GiB less free memory on a Spark than there is, and this can last. `DS41_TP2_AVG_CAP=auto` then keeps fewer experts in RAM (76 fewer in one measured case on one Spark; with two, both keep fewer), and images and long prompts can be refused earlier. `sudo sysctl -w vm.watermark_boost_factor=0` prevents it. To keep the setting, put `vm.watermark_boost_factor = 0` into a file in `/etc/sysctl.d/`. A boost that is already active and stays ends with a restart of the machine.

### Files of a pack

One and two Sparks · each Spark needs ten files

| File, `<r>` is the rank | One Spark | Two Sparks, each |
| :--- | ---: | ---: |
| `rank<r>.experts.bin`: the 15,360 routed experts, with two Sparks half of each | 278.0&nbsp;GB | 139.0&nbsp;GB |
| `engram_L1_rank<r>.bin` and `engram_L14_rank<r>.bin` | 209.7&nbsp;GB (2 × 104.9) | 104.9&nbsp;GB (2 × 52.4) |
| `rank<r>.ds41`: everything else | 18.4&nbsp;GB | 13.6&nbsp;GB |
| `ds41_cert_int8_head_rank<r>.bin`, `cert_int8_manifest.json`, `engram_manifest.json`, `engram_hash_meta_1214.bin`, `pack_manifest.json`, `tokenizer.json` | small | small |
| **Together** | **506.9&nbsp;GB** | **257.8&nbsp;GB** |

The start checks the header and the table of `rank<r>.experts.bin`, but not the weights in it, because reading the whole file would take too long. `DS41_VERIFY_EXPERTS_SHA256=1` checks them too.

## Fixes in detail

These are the fixes of v0.19.0, for any number of Sparks. Those of v0.20.0 are in [Running ds41-fast](running.md#fixes-in-v0200).

- **Pauses during decode when `DS41_PEERS` is a Wi-Fi network (two to four Sparks):** every 10&nbsp;s rank 0 asked the other ranks over TCP whether their memory runs low, and the step waited for the answers. A lost packet cost 0.3 to 1.4&nbsp;s. While a request runs, the question now goes over the cables. v0.18.0 has the same pauses.
- **Wrong prompt `logprobs` from 129 to 192 tokens (issue [#63](https://github.com/knapcio/ds41-fast/issues/63), reported by `@FedotCompot`):** `/v1/completions` with `echo` and `logprobs` returned wrong values that changed from call to call when a prompt, or the last chunk of a longer one, had 129 to 192 tokens. Two GPU streams raced for the compressed KV. Prompts up to 192 tokens are now scored with the prompt kernels, so the values no longer jump between 192 and 193 tokens; those for up to 128 tokens change slightly. Generated answers were not affected.
- **Memory that arrives too slowly:** when free memory is cut into small pieces, Linux needs up to several seconds for each page that the context memory asks for. On three and four Sparks, one that needs more than 15&nbsp;s in total would miss the deadline of that step, and the whole cluster would have to be restarted (found by reading the code, not reproduced). Now a Spark asks for no more pages after 5&nbsp;s, and the server tries once more, only for what the request needs. Other requests wait during the two tries, about 10&nbsp;s and at worst about 17 to 20&nbsp;s (calculated, with the slowest page seen so far, 3.7&nbsp;s). If the second try fails too, the context memory does not grow for 30&nbsp;s. A request that does not fit then gets HTTP 503 (529 on `/v1/messages`) with the text to try again in a minute, and the server goes on. An image on one or two Sparks can need the two tries twice. A single page that takes much longer than 3.7&nbsp;s can still miss the deadline. Tested with a forced shortage and shorter time limits than in the release: on one Spark (2&nbsp;s) one 256K prompt got its memory with the second try, and another one was served after idle conversations were dropped. On two Sparks (0.06&nbsp;s) one of six 256K prompts sent at the same time was served and five got the 503, while the answer beside them kept its text and paused for 1.0&nbsp;s at most. [Long pauses](running.md#long-pauses) has the details.
- **Failed allocations and thread starts:** when the system had no memory or no thread left, three places of the Engram code kept half of their work, and the process could end later at another place. They now undo it and pass the error to their caller.
- **`/v1/messages`:** if a client disconnects while the engine has not accepted its request yet, the request is dropped, as on `/v1/chat/completions`. Before, its prompt could still be computed.
- The server now appends to its log. Before, it could write over the `WATCHDOG_KILL` line, which says that the watchdog stopped the server because memory ran low.
- **Clearer logs and smaller fixes (reported by Christopher Owen):** every rank says when it goes on without packed matrices, without the drafter's INT8 head or graph, or without a cuBLASLt plan. A request whose numbers turn out to be damaged also drops the cached prompts that share memory with its source. A conversation that cannot fit on the SSD no longer evicts the others first. `DS41_PEERS`, `DS41_SPARKNET_SINGLE_LANE_MAX_BYTES` and the names in `DS41_SPARKNET_MAP` are read strictly.
- **Front end (found and reported by Christopher Owen):** numbers and tools in a prompt are written exactly as DeepSeek's own encoder writes them, also floats halfway between two shortest texts and `tools` in a developer message. A `tool_choice` object without `type` now works. `tool_choice` `none` and a named tool also apply to the tools that system and developer messages declare. `/metrics` counts refused checkpoints of prompts with images as `reason="other"`. The server refuses to start without `--tokenizer`; `--allow-scaffold` allows that only with a test engine.
- **Start of the cluster (two to four Sparks, found and reported by Christopher Owen / `@christopherowen`):**
  - A foreign or silent connection to a port of `DS41_PEERS` no longer blocks or breaks the start. The port stays open until the right rank has greeted, and every wait has a limit and says in the log which rank it is waiting for. The limit behind the RDMA links follows `DS41_RDMA_SETUP_TIMEOUT_MS`. A rank that is lost while the ranks compare their settings ends the start on the others too. A port of rank 0 that leaves no room for the ports above it is refused.
  - All ranks use the smallest prompt chunk that fits any of them. Before, each one chose its size from its own free memory, and the start failed if two differed.
  - A rank pack with other weights than those of the other ranks is refused, also where only the weights differ that every rank keeps whole. So is a pack made with other packer options, such as `--replicate-shared` on one rank only. Packs from packers before v0.7.0 count as equal to new ones when their weights are the same.
- **Issue [#61](https://github.com/knapcio/ds41-fast/issues/61), reported by `@zhengzhanpeng`:** the cause is not found. v0.19.0 only improves the diagnostics: when the ring is poisoned, every rank logs the first fault, its code, and the number of the last ring operation that its GPU had signalled. `DS41_PREFILL_PAIRED_32K_W1W3=0` turns the paired path off.

## Known limits

- **One and two Sparks:** speed depends on the SSD and on the text. After a change of topic, decoding is slower for a while.
- **One Spark:** several prompts of 11K to 16K tokens that arrive together are slow if each continues from a cached beginning, for example the same long system prompt. Such prompts cannot share their reads from the SSD, so they run one after the other.
- **Little free memory:** when Linux has no free memory pages of 2&nbsp;MiB left and a request needs more context memory, the server tries twice to get it. Other answers wait meanwhile, about 10&nbsp;s and at worst about 17 to 20&nbsp;s (calculated), and an image on one or two Sparks can need this twice. A client that disconnects is noticed only afterwards. If both tries fail, the context memory does not grow for 30&nbsp;s, and a request that does not fit gets HTTP 503 (529 on `/v1/messages`) with the text to try again in a minute. This is unlikely on three and four Sparks, which have much more free memory.
- **Two Sparks, a drive that fails:** the request in progress ends with an error, and the server refuses new ones until you restart the cluster ([what to do](running.md#after-an-error-that-stops-the-engine)).
- **Engram files:** if you swap an Engram file for another one of the same size and the pack has no `engram_manifest.json`, the start does not notice it. Keep the manifest with the pack.
- **Vision weights** are not part of the comparison of packs at the start. If the packs of two Sparks differ only there, the start does not notice it. Pack once and copy each Spark its share.
- **`DS41_NVME_KV` (off by default):** when a request turns out to have damaged numbers, its cached prompts in memory are dropped, but a copy that is already on the SSD is not. `python3 scripts/nvme_kv_ctl.py wipe` on every Spark removes all stored conversations.
- **`logprobs` in the chat API:** `/v1/chat/completions` ignores this field without saying so. `/v1/completions` with `echo` and `logprobs` returns the values of the prompt.

[TP=1](tp1.md#limits) and [TP=2](tp2.md#limits) list the other limits of one and two Sparks.
