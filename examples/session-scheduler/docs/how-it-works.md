<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# How the session scheduler works

> [!WARNING]
> **Experimental.** Keys, defaults, metrics and log fields can change between builds. The defaults were measured on one model and one GPU type. Check them on your own traffic before you rely on them.

The Dynamo session scheduler is a router plugin, type `session-scheduler`, for many tenants running agent sessions on one shared pool. It is built on the same [plugin surface](plugin-surface.md) that you can write your own scheduler on.

It runs on the prefill router of a disaggregated deployment as a request classifier and dispatch gate. It decides which sessions hold a seat, in what order waiting sessions get one, and when each turn may leave the router queue. The goal is that every tier with an on-time goal meets it, and that spare capacity goes to best-effort work.

## What it does

For every request, called a turn, the plugin does four things:

1. **Classify.** It reads the tenant, tier, policy class and session id the gateway and client sent, and gives the request a queue lane keyed by its session. A turn of a new session gets a due time: its arrival plus its tier's wait limit.
2. **Refuse early.** In a tier whose sessions take turns, a new family that would wait too long is refused at once with HTTP 429. See [Taking turns](#taking-turns).
3. **Queue.** The turn waits in the router's policy-class queue. Each session has its own lane, so a held session blocks only itself.
4. **Gate.** Before a turn leaves the queue, the plugin answers Go or Hold. A turn of a seated session goes. A session without a seat waits in the lobby until the seat checks pass. A turn still waiting at its due time gets a plain HTTP 429.

```mermaid
flowchart LR
    Client["Client + gateway<br/>tenant, tier, class, session"] --> FE[Frontend]
    FE --> PR["Prefill router"]
    PR -->|classify| SS["Session scheduler"]
    SS -->|"lane = session, due time"| Q["Policy-class queue"]
    Q -->|"each head: Go or Hold"| SS
    Q -->|Go| PW["Prefill worker"]
    PW --> DW["Decode worker"]
    PW -.->|"forward-pass metrics, KV state"| SS
```

## Concepts

| Term | Meaning |
| --- | --- |
| Tier | The commercial priority of a tenant. You choose the names and how many there are; these pages use `gold`, `silver` and `bronze` as the example. A tier has a place in the order of tiers, a wait limit and a rule for when it is full. |
| Class | The performance level: a router policy class with its own `slo_ttft_ms` and `slo_itl_ms`. The example policy has `standard`, with targets for time to first token (TTFT) and inter-token latency (ITL), and `best_effort`, with an ITL target only. |
| On-time goal | The share of a tier's turns that must meet the TTFT and ITL targets of its class (`on_time`), for example 0.9 for gold. A tier and class with a goal is a promised pair. A tier with no goal is best effort. |
| Seat | A session admitted to run. A seated session's context is booked against KV. |
| Lobby | Sessions waiting for a seat. The next seat goes to the best tier that has a waiter, and within a tier to the tenant with the fewest seats. |
| Family | A root session and the subagents that name it as parent. A family holds one seat and one place in line. |
| Stopping point | A gap in which a family can give up its seat: a hint from the client, a long think time, an idle seat, or a set number of requests. Seats rotate only at stopping points. |
| Paused | A family that gave up its seat and may come back. It books no KV while it is paused. |
| HOT and TOTAL | The two KV budgets. HOT is decode GPU memory (HBM) for turns in flight. TOTAL is where every seated family's context is booked between turns: the larger of the prefill pool's HBM and its DRAM, or the shared KV pool. |

Each tier also says what happens when more families want a seat than fit (`when_full`):

| `when_full` | Behavior | Example tier |
| --- | --- | --- |
| `protect` | Seated sessions keep their seats. The tier caps its own seats at what KV and compute can serve on time, so new sessions wait rather than slow the seated ones. | gold |
| `cycle` | Families take turns. At a stopping point a seated family gives its seat to one that waits, and joins the line again with its next turn. The scheduler paces this so that each family gets a turn within the tier's wait limit, and refuses new families early when they would not. | silver, bronze |
| `share` | Seats spread across waiting families. Seats go to higher tiers first when those need them. | none; an option for best effort |

## Taking turns

In a tier with `when_full: cycle`, families take turns. At a stopping point a seated family is paused and the next waiter takes its seat. If nothing limited how many families join, the wait to get a seat back would grow without bound under overload.

So a new family is let in only while its forecast wait fits the tier's `max_wait_s`. Otherwise its request gets an immediate HTTP 429 with the reason `no_capacity`, so a gateway can send it elsewhere or the client can retry. It is not in line yet, but it keeps its place among those refused: the families refused before it count in its forecast while they retry, so they are let in first. This is on by default for every `cycle` tier. A subagent of a family that is already in is never judged as a new one.

### The forecast

For each tier the plugin knows:

- S, the tier's family seats;
- N, the families in the rotation: seated, waiting, and those that went idle in the last 15 minutes, each idle one weighted by its chance of coming back soon;
- R, how many seats the tier's waiters get per second, measured while families wait.

The forecast wait of one more family is `(N + 1 - S) / R`. While the tier is still adding seats, R counts them only as far as decode has room for more. The forecast is an average, and seats come free in bursts, so it is multiplied by a correction read from recent families: how long they really waited against what was forecast. The correction is never under 1, and it is 1 until 20 families have been judged. `advanced.let_in_on_time` sets the share of recent families it must cover.

A new family is let in while the corrected forecast is at most `admit_below` x `max_wait_s`, by default 90% of the limit.

The rule acts only when it is needed. Until families have been waiting for a while (5 minutes, or half the limit when that is shorter), every family is let in. A free seat with nobody in line is always given, to one of the first eight families refused if there are any.

#### Families already waiting come first

One more rule holds however good the forecast looks. While a family that lost its seat has waited half of `max_wait_s` to get one back, no new family of that tier is let in. In a tier without an `on_time` goal, such as `bronze`, it is `admit_below` x `max_wait_s` instead of half. People already let in were promised a turn within the limit.

### Worked example

```yaml
request_classifier:
  parameters:
    tiers:
      silver: {on_time: 0.7, when_full: cycle, max_wait_s: 180}
```

Say silver holds S = 100 seats and its waiters get R = 0.4 seats per second. 120 families are seated or waiting, and 30 idle ones weigh 10 in all, so N = 130. A new family's forecast is `(130 + 1 - 100) / 0.4` = 78 seconds. With a correction of 1.2 that is 93 seconds, under 0.9 x 180 = 162, so it is let in. At N = 155 the forecast is 140 seconds, corrected to 168, and the family gets a 429 `no_capacity`.

### Coming back

A family whose seat the scheduler took always comes back to the line, however full the tier is, unless `keep_place_s` on the tier sets a limit. It joins behind every family already waiting and ahead of those that come later, so it cannot wait for ever. A family that left by itself is judged like a new one after 15 minutes. Before that it joins the line without being judged, but its turns can still be refused at the wait limit. So can a turn of a subagent that starts after its parent has finished. [Headers and hints](client-contract.md#coming-back) has the full rules, and what happens to clients that give up.

The settings are under [Early refusal](configuration.md#early-refusal), and the metrics under [Turn-taking metrics](monitoring.md#turn-taking-metrics).

## When to use it

The scheduler needs a KV pool that all prefill workers share, such as Mooncake.

Use it when:

- Several tenants share one pool and send multi-turn agent sessions with long contexts and subagents.
- You promise tiers different service levels and the pool is sometimes overloaded.
- You run disaggregated prefill and decode with KV-aware routing and a shared KV pool.

Do not use it when:

- The prefill workers share no KV pool. Use a scheduler that keeps each agent on its worker: see [Without a shared pool](configuration.md#without-a-shared-pool).
- Load never exceeds capacity. Without contention nobody waits for a seat, and the plugin adds little.
- You run more than one frontend replica for one model. Session state lives in one frontend process.
- The prefill hop is not KV-routed. A request classifier runs only on a KV-routed prefill hop. With another router mode there, Dynamo serves requests without the scheduler and logs a warning.

## How it differs from the router alone

| | Router with policy classes | Session scheduler |
| --- | --- | --- |
| Unit of admission | Request | Session, or family of sessions |
| What it admits against | Worker busy thresholds; reject at the class due time | Seats booked against KV (HOT and TOTAL), and a forecast of TTFT and decode step time |
| KV between turns | Prefix cache, best effort | Each seated family's context stays booked. A paused family books nothing, and its KV stays only as long as the cache keeps it. |
| Overload | Classes share by weight; every tier degrades | Best-effort work gives way first, by as much as the tiers with a goal need |
| Within a tier | Per-request order (EDF, FCFS, WSPT) | `protect`, `cycle` or `share` per tier, by family |
| Client contract | Optional class header | Tenant, tier, class and session headers; optional hints |

The plugin uses the router's queue, policy classes and worker selection. It does not replace them.

## What it needs

| Need | Why | Where to set it |
| --- | --- | --- |
| A KV pool that all prefill workers share | A session's turns may run on any prefill worker, and seats book context against the pool. Without it, prompts are computed again and seats book HBM alone. | [Deployment](deployment.md#dram-tier-and-the-total-budget) |
| A frontend with `--router-mode kv` and `--router-policy-config <file>` | The plugin is a request classifier on the KV router. It reads the policy file at startup. | [Quickstart](quickstart.md) |
| A Dynamo build with the request classifier and dispatch gate on the prefill router | The plugin classifies each request, keeps it in a per-session queue lane, and answers Go or Hold before dispatch. Builds without the `session-scheduler` entry in the plugin catalog fail at startup with an unknown classifier type. | Default wheel and runtime images (`custom-policy` feature) |
| Disaggregated prefill and decode, prefill KV-routed | TOTAL reads the prefill pool, HOT the decode pool. The shipped policy and results assume disaggregation. | [Deployment](deployment.md#topology) |
| A speed table for your model and GPU | The forecasts start from its step times. The policy file is refused without one. | [Deployment](deployment.md#step-table-and-forward-pass-metrics) |
| Forward-pass metrics (FPM) on every worker | The TTFT and decode forecasts are fitted to measured passes, and read the engines' queues from them. | `DYN_FORWARDPASS_METRIC_PORT`, `DYN_FPM_PUBLISH_MODE=full`, `DYN_FPM_REQUEST_DETAIL=1` |
| vLLM prefill flags that match the policy file | The forecast runs a model of the engine's queue with these values. | [Deployment](deployment.md#engine-flags) |
| A gateway that sets tenant, tier and class headers | The plugin trusts these headers. Clients must not set their own tier. | [Headers and hints](client-contract.md) |
| A single frontend replica per model | Seats, lobby and session state live in one process. | - |

## Known limits

- **One frontend replica per model.** Seats and the line are kept in one process and are not shared.
- **It does not keep an agent on its worker.** Without a shared KV pool, many turns move to a worker that does not hold their prompt. See [Without a shared pool](configuration.md#without-a-shared-pool).
- **A wait limit holds only while the tier has enough capacity.** For a family that waits to get its seat back, the limit is what rotation aims for. When a protected tier nearly fills the pool, the tier below it loses seats, and its limit becomes a target that waits can pass. The gauge `rotation_bound_broken` is 1 when the forecast says the limit cannot be kept. Treat it as the signal to add capacity.
- **A few waits pass the limit, mostly while the seats first fill.** Simulated, case B, `silver` seats that came later than 1.1 times the limit, in two hours with about 2,200 `silver` users:

  | `silver`'s `max_wait_s` | Seeds | Version before | This version | Longest wait, this version |
  | --- | --- | --- | --- | --- |
  | 180 | 53, 59, 61, 67 | 35, 34, 68, 57 | 23, 19, 46, 53 | 228 to 277 s |
  | 300 | 53, 59 | 73, 0 | 0, 0 | 290 and 291 s |
  | 600 | 53, 59, 61, 67 | 0, 0, 3, 0 | 0, 0, 3, 0 | 552 to 700 s |

  On the version before, nearly all of those at 180 and 300 seconds came in the first 20 minutes. `silver` met its on-time goal in all of these runs. **Do not take the lower counts as a fix.** On GPUs, with one run of case B on each version and the same users (seed 59), this version had more late `silver` seats, 54 against 19. The longest wait was 217 seconds. In simulation one seed also got worse: on seed 53 at 180 seconds fewer seats were late, 23 against 35, but the longest wait rose from 209 to 277 seconds.
- **New users of a full best-effort tier are told "full".** In case C, with its small KV pool, `bronze` takes turns with a limit of one hour. Simulated on seeds 53, 59, 61 and 67, 566 to 878 of about 2,200 new `bronze` users got a 429 `no_capacity` before their first seat. They are let in in the order they came. 340 to 375, nearly a sixth, never got an answer in the two hours. All of them came in the second hour. The version before refused 532 to 832, and left 341 to 392 without an answer.
- **In case C, a few `silver` users can wait too.** On seed 53, 18 of 653 `silver` users got a 429 first and three `silver` seats came late, after 235 seconds at most. The version before had none there, and a longest wait of 17 seconds. On the other three seeds the longest wait was 15 seconds or less.
- **Prompts of a tier without a goal can delay the tiers above it.** Once sent to a prefill worker, a turn is not overtaken. In [live case A](#case-a), the prefill workers had been sent more than twice as many new `bronze` tokens in the 2 seconds before a late `gold` turn as before one on time. No setting that we tried fixes this without losing output.
- **When many users arrive at once, some are seated after a wait limit of a few minutes.** This is a known fault, not a setting to tune. See [A rush of new users](#a-rush-of-new-users).
- **A tier whose families do not pause turns over slowly.** Seats rotate only at stopping points.
- **It does not yet use how a reply ended.** Dynamo can tell it whether a reply ended in a tool call, but it does not read that. Without pause hints from the client, a family reaches a stopping point only after 64 requests or 120 idle seconds. Our published results are with hints. On two seeds of case B in simulation, turning them off made no clear difference to `gold` or `silver`. Other cases and real clients are not measured. See [Stopping points](client-contract.md#stopping-points).
- **A seat on a `cycle` tier can be short.** `cycle_stops` and `min_seat_s` are not minimums. Once a family has waited half of `max_wait_s`, a seated one gives way at its next stopping point. Simulated on the version before this one with the shipped policy (`max_wait_s` 180, `min_seat_s` 120) on seeds 53 and 59: with 1,140 long-staying `silver` families, 27% and 25% of the `silver` seats that rotated had lasted less than 120 seconds, and 9% and 8% no more than about 6 seconds. In case B, 4% and 8% had lasted less than 120 seconds. The half-limit rule made 99% and 97% of the rotations with the long stays, and 72% and 82% in case B.
- **A tier near its own limit crowds out the tier below it, and a few of its own users wait long.** Simulated with `gold` close to filling the pool, seeds 53 and 59, the longest wait of a `gold` user in line was 400 and 453 seconds, more than its limit of 180. `silver` waited up to 770 and 706 seconds. On the version before, it was 243 and 453 for `gold`, and 915 and 706 for `silver`. So on seed 53 `gold` got worse: its seats later than 1.1 times the limit also rose, from 69 to 85. Size the pool so that the top tier fits with room to spare.
- **Large families can see late turns in a burst, on a tier with the family cap.** When the pool is full, a family of such a tier runs only its share of turns at once, so a parent that starts many subagents waits for some of them. In the example policies `silver` has no family cap (`family_cap: false`) and `gold`, as a `protect` tier, has none either. The price is that a family with many subagents takes more of decode from the others.
- **A tier without a goal can hold seats that it cannot use.** Its seats are limited by KV, but its turns by the decode limit that protects the other tiers. In [live case B](#case-b), about 219 `bronze` families had a seat at a time, and about 20 of their turns ran. So a family with a seat can still wait long for its next turn. That was version 2 of the [live runs](#live-runs-on-gpus). On version 1, it was 160 seats and 26 turns. Count running turns, not seats, to see what such a tier gets: `in_flight` beside `seated` in [`scheduler.seats.jsonl`](monitoring.md). When `gold` and `silver` fill decode, `bronze` nearly stops for 10 to 20 minutes, and most of its users wait through the same stop. `when_full: share` does not avoid that. Simulated on the version before this one with seeds 53, 59, 61 and 67, `share` in case B gave 8% to 21% more `bronze` output than `cycle`, and 55% to 96% of the users still waited 10 minutes or more. Its longest waits in minutes 15 to 75 were 25 to 29 minutes, against 10 to 19 with `cycle`. In case C, 22 to 45 families then waited more than an hour between two turns, against none.
- **Engine and cache facts are typed by hand.** The scheduler cannot read the shared pool's size or the prefill engine's step limits yet. Wrong values give wrong forecasts, so state what the engines really run.
- **The defaults do not adapt to another model or GPU.** They are fixed values in the code. The forecast itself is fitted to your engines while it runs.
- **Without first-token targets, the default prefill limit only makes new users wait.** In simulation the median new user waited minutes for a first answer. If no class in the policy has such a target, raise the limit. See [No first-token target](configuration.md#no-first-token-target).
- **It works best when refused users go elsewhere.** If every refused client keeps retrying, the door stays shut and new families wait outside instead of in line.
- **Refused families are let in in order, but no sooner.** With the same room, an order only moves the wait from some users to others. **The middle wait of a new `silver` user about doubles, while the longest drops.** See [Refused users keep their order](#refused-users-keep-their-order).

### After a start

Earlier versions kept new users of a tier without a goal (`bronze`) out for up to 10 minutes after the frontend started, and then let them in together. Their prompts filled the prefill queues, and turns of the tiers above got their first token late. There are two changes for it:

- **Best effort starts at once.** Such a tier gives way while a tier above it runs late. With fewer than 30 judged turns, the scheduler now counts only the lateness that those turns prove, and it reads turns from the start.
- **A `bronze` turn waits while its prompt would make a `gold` or `silver` turn late.** It waits at most for its own tier's `max_wait_s`.

Live runs on GPUs, seed 59, two prefill and two decode workers, share of turns on target in the first 15 minutes of load, `gold` / `silver`:

| Run | Before the changes | After | Policy classes |
| --- | --- | --- | --- |
| Case A | .934 / .924 | .968 / .970 | .999 / .991 |
| Case A with a burst of `silver` users at minute 30 | .852 / .866 | .974 / .961 | 1.000 / .993 |

There is one run in each cell, with the same users. The policy classes ran at the same time as the runs before the changes. The session scheduler still has more late turns than they do in these minutes. "After" is not this version, but version 1 of the three in [Live runs on GPUs](#live-runs-on-gpus). In the first 15 minutes of case B, version 2 had .949 / .923, against .927 / .873 for version 1.

### Refused users keep their order

This version lets families that were told "full" in in the order they were first refused. Before, each retry was judged on its own, so a user who came later could get in first, and a few were refused for more than an hour.

Simulated, case B, new `silver` users who came in minutes 15 to 75, the version before this one against this one:

| | Seed 53 | Seed 59 |
| --- | --- | --- |
| From the first try to a seat, middle user | 352 to 855 s | 704 to 1,213 s |
| The same, p90 | 1,771 to 1,012 s | 2,639 to 1,373 s |
| The same, longest | 4,795 to 1,110 s | 5,238 to 1,452 s |
| Never let in | 17 of 761 to 0 of 757 | 42 of 722 to 0 of 721 |
| Never let in, whole run | 192 to 210 | 265 to 279 |

- **This is the price of the order: the middle user waits about twice as long.** The first three rows leave out users who never got a seat.
- **More users wait 10 minutes or more.** On seed 59, 47% of the `silver` users did at least once, against 28% on the version before.
- **Nobody extra gets in.** As many users are told "full", and slightly more are never let in over the whole run. They are now those who came last. On the version before, some of them had come in the first hour.
- **The order is not exact.** When a seat is free and nobody is in line, it goes to one of the first eight refused. A user who is between two tries can be passed for a few seconds.

The version also has a second change: the door counts on new seats only as far as decode has room for them. See [A rush of new users](#a-rush-of-new-users).

What both changes do to the promises and the output, this version against the one before. Each cell has seed 53, then seed 59, over the same minutes as the table in the next section:

| | `silver` on time, turns of users let in | Weighted output on time | `bronze` output |
| --- | --- | --- | --- |
| Case B | .989 to .988 / .986 to .988 | -0.3% / -0.5% | +8% / +10% |
| Case B with a `silver` limit of 600 seconds | .970 to .969 / .974 to .977 | -0.6% / -0.2% | +11% / +8% |
| Case B where 20% of `gold` and `silver` stays end without a word | .989 to .992 / .990 to .992 | -0.5% / +0.1% | +10% / +12% |
| Case B with 1,140 `silver` families that stay | .966 to .967 / .971 to .976 | -0.1% / +0.9% | +4% / -15% |
| `gold` near its limit | .954 to .972 / .932 to .935 | +0.3% / 0.0% | -4% / +2% |
| Case A | .983 to .979 / .988 to .988 | -0.1% / 0.0% | 0% / 0% |
| Case A with a burst of `silver` users | .975 to .975 / .968 to .971 | 0.0% / +0.1% | 0% / 0% |
| Case C | .973 to .969 / .979 to .979 | -0.2% / 0.0% | +1% / 0% |

`gold` met its goal in every run, and total output changed by -0.6% to +0.5%. The changes in the first two columns are within what a tiny change of one setting does: see [Where the numbers come from](#where-the-numbers-come-from).

### Tiers that take turns

The version before this one changed how seats and turns are given out while decode is full. [Live runs on GPUs](#live-runs-on-gpus) says which of these changes have run live.

- **A family's subagents run at once.** Before, they waited while decode was full and the family already ran its share. That wait was often close to the whole first-token target. It is a setting, `advanced.tiers.<tier>.family_cap`, and the example policies turn it off for `silver`.
- **Seats are not emptied for a line that no seat can help at the moment.** While decode or prefill is full, taking a seat from an idle family frees nothing right away. The scheduler used to take many seats then, and families lost theirs with nobody seated instead. Now one seat goes every 5 seconds until the line moves.
- **A family about to pass its limit may use decode's reserve.** The scheduler normally keeps 10% of the output-speed target free. A family that has waited 90% of `max_wait_s` is seated into that reserve, as long as every running turn is still forecast to meet the target. A new family of the highest tier may use it at once.
- **Higher tiers go first on decode.** While decode holds the first waiting family of a tier, further turns of families in lower tiers wait, at most 10 seconds from their arrival, or 120 in a tier without a goal. A family with nothing running is never held for this. The hold is `higher_tier` in the logs and metrics. "Higher" follows `tier_order`.
- **`bronze` takes turns too.** The example policies set it to `cycle`. Those let in keep moving, and new `bronze` users are told early when the hour can't be kept. Before, it was on `share`.
- **The door for best effort stays open longer.** New families of a tier are not let in while a returning one has waited too long. In a tier without a goal that is now 90% of `max_wait_s` (`admit_below`) instead of half. Tiers with a goal keep the half.

Simulated, two prefill and two decode workers. **The tables and figures in this section compare the version before this one with its own predecessor.** They were not run again on this version. Each cell has seed 53, then seed 59. The minutes are 15 to 75, but 30 to 105 for the `silver` families that stay, and 15 to 60 where stays end without a word and for `gold` near its limit:

| | `silver` on time, turns of users let in | Weighted output on time | `bronze` output |
| --- | --- | --- | --- |
| Case B | .935 to .989 / .952 to .986 | +3.5% / +3.8% | -12% / -22% |
| Case B with a `silver` limit of 600 seconds | .937 to .970 / .904 to .974 | +3.1% / +6.2% | -18% / -21% |
| Case B where 20% of `gold` and `silver` stays end without a word | .962 to .989 / .971 to .990 | +2.9% / +3.2% | -19% / -28% |
| Case B with 1,140 `silver` families that stay | .904 to .966 / .922 to .971 | +5.4% / +4.0% | -17% / -6% |
| `gold` near its limit | .899 to .954 / .912 to .932 | +0.3% / -0.1% | +12% / -2% |
| Case A | .986 to .983 / .987 to .988 | +0.3% / +0.1% | 0% / 0% |
| Case A with a burst of `silver` users | .976 to .975 / .967 to .968 | -0.6% / +0.2% | -1% / 0% |
| Case C | .970 to .973 / .976 to .979 | -0.5% / -0.1% | -3% / -1% |

All rows come from the `expected.json` of those two versions, in the history of this repository. Total output changed by -1.5% to +0.8% in these runs, and `gold` met its goal in every one. Three results come from runs that are not in that file:

- **Case B on seeds 61 and 67:** +2.7% and +3.9% weighted output on time, -28% and -23% `bronze` output.
- **Case B with four times the `bronze` users,** seeds 53 and 59: +2.9% and +3.6%, and -13% and -18%.
- **The burst on seeds 61 and 67:** +0.5% and 0.0% weighted output on time.

New `gold` users get their first seat sooner: in each of these runs nine in ten waited 0.3 seconds or less. Before, that figure was up to 5.8 seconds.

What got worse:

- **`bronze` pays for `silver` in case B.** Its output is 12% to 28% lower on the four seeds. On three of them, 87% to 96% of the `bronze` users waited 10 minutes or more for a turn at least once. Before, that was so on one seed, and about 10% on the others. The very long waits are shorter: the longest between two turns, over the whole run, was 745 to 1,195 seconds, against 1,601 to 1,769.
- **In case C, new `bronze` users are told "full"** instead of waiting in line: see [Known limits](#known-limits). In return, no `bronze` user let in waited more than an hour between two turns, which holds on this version too. Before, 10 to 51 did.
- **With `gold` near its limit, a few new `gold` users still wait long.** In minutes 15 to 75, 16 and 9 waited more than 10 seconds for a first seat, against 39 and 49 before. The longest waits were 218 and 125 seconds, against 244 and 54. The limit is 180. This version has 19 and 9, and 265 and 125 seconds. Two more runs of seed 53, with limits of 179 and 181 seconds for `silver`, had 2 and 13, and 21 and 125 seconds.

### A rush of new users

When many new users arrive within minutes, the scheduler lets in more of them than it can seat in time. Some then get their first seat after `max_wait_s`.

**How large.** Simulated, not on GPUs: two prefill and two decode workers, 1,200 users in the first 10 minutes, and a `cycle` tier (`silver`) with a limit of 180 seconds. A run is 2 hours and has about 2,200 `silver` users.

| Seed | 53 | 59 | 61 | 67 | 131 | 137 | 139 | 149 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `silver` users seated later than 1.1 times the limit | 157 | 364 | 88 | 111 | 31 | 50 | 56 | 51 |
| Longest wait, seconds | 258 | 353 | 235 | 265 | 233 | 252 | 262 | 261 |

- **When.** Most in the first 20 minutes, while the tier's seats fill for the first time.
- **What still held.** `gold` and `silver` met their on-time goals in every run.
- **The table is from an earlier build.** On this version, seeds 53, 59, 61 and 67 have 23, 19, 46 and 53 `silver` seats later than 1.1 times the limit, against 35, 34, 68 and 57 on the version before. That count also has the families that waited to get a seat back.
- **When all 1,200 users come within 2 minutes,** far more are late. On seeds 53 and 59 this version has 713 and 1,008 such seats in two hours, and the longest wait is 484 and 482 seconds. The version before had 715 and 1,008. So neither change of this version helps here.
- **With a limit of 600 seconds** almost nobody was late: 3 seats on one of the four seeds came later than 1.1 times the limit, and none on the others. See [Known limits](#known-limits).
- **With a slower start** there were about 90% fewer: 64 when the users arrived over 30 minutes and 54 over 60, against 582 over 10 (seeds 53 and 59 together, counted in the seat log). The late ones came when the seats first filled, not at the start. The users are drawn anew for each speed, so this is a comparison of like loads, not of the same users.

**Why.** The forecast for a new family looks at how fast waiters got seats in the last minutes. While the seats fill for the first time, most of them are new seats, and that ends when decode is full. In one simulated run of case B we saw the door let in about 200 families around minute 10 on such a forecast. This version counts new seats only as far as decode has room for them. In simulation that lowers the late seats of case B, but not those of a 2 minute rush, and the one live run did not show it: see [Known limits](#known-limits). So there is another cause that we have not found.

**What did not help.** A brake on giving up seats while prefill is full was tried. It halved the late seatings on the seeds it was built on, and did not lower them on four new ones (188 without it, 221 with it), so it is not in.

**What you can do.** Bring users over in steps, or set a longer `max_wait_s` for the tier.

### Where the numbers come from

The figures in these pages are simulated unless they say live. They come from development builds. Those are not public, so you cannot rebuild them. The table numbers them, so that figures of one build can be told from those of another. [Compare schedulers](compare-schedulers.md#cases-a-and-b) says which builds its own tables come from.

| Figures | Build |
| --- | --- |
| Late seats in a rush of new users, slower starts, and hints that are off by 20% | Build 1 |
| `gold` close to its own limit, with its wait limit at 600 seconds | Build 2, an earlier state of this scheduler |
| The brake that was tried, the rule for returning families, and earlier live runs | Other earlier builds |

Build 2 made the same decisions as build 1 in the six runs that were compared: four of case B and one each of cases A and C, byte for byte.

All of these runs used policies with `budget_tokens` 8192, `long_prefill_tokens` 1024 and `adaptive` on, and a `max_wait_s` of 600 for `gold`. The example policies now have the values that their engines run, and 180 for `gold`.

The version before the change to how best-effort work starts was compared with build 2 in simulation, with the old policy values and one seed (59):

- **Cases B and C: the same requests, refusals and prices.** In case B two pairs of `silver` families gave up their seats in another order, because a pause that a client announces now counts for 24 hours at most.
- **Case A: the same within noise.** The router asked about the sessions that wait in another order, and that order can move a rotation by a few seconds. In case A one `bronze` family gave up its seat 8 seconds earlier. `gold` on time was 0.977 instead of 0.978, `silver` 0.976 in both, and weighted on-time output 0.2% lower. Three more orders gave one or the other of these two results.
- **In a live router that order is random in each process,** so two runs of one build can differ for this reason alone.

With the present policy values, that version also met both goals in cases A and B (seed 59). The figures of the present version are in [`expected.json`](../simulation/expected.json), not in this table:

| Seed 59, minutes 15 to 75 | A, old values | A, present values | B, old values | B, present values |
| --- | --- | --- | --- | --- |
| `gold` on time, turns of users let in | 0.977 | 0.976 | 0.993 | 0.992 |
| `silver` on time, turns of users let in | 0.976 | 0.966 | 0.938 | 0.925 |
| `silver` on time, all turns offered | 0.976 | 0.966 | 0.928 | 0.914 |
| Weighted on-time output, tokens a second | 16,380 | 16,317 | 24,037 | 23,970 |
| New `silver` users never let in | 0 | 0 | 64 of 722 | 81 of 731 |
| `silver` seatings later than 1.1 times the limit, whole run | 0 | 0 | 364 | 146 |

In case B these differences are within the spread between runs that follows, except for the late seatings with the old values.

**A tiny change can move case B by a lot.** We ran it in simulation with a `max_wait_s` of 179, 179.5, 180.5 and 181 for `silver` instead of 180, and changed nothing else. The ranges over these four runs and the one with 180, in minutes 15 to 75:

| | Seed 53 | Seed 59 |
| --- | --- | --- |
| `silver` on time, turns of users let in | 0.922 to 0.967 | 0.925 to 0.948 |
| Weighted on-time output, tokens a second | 24,174 to 24,778 | 23,970 to 24,314 |
| New `silver` users never let in | 20 to 29 | 44 to 81 |
| `silver` seatings later than 1.1 times the limit | 33 to 51 | 82 to 199 |

So do not judge a change on a single run. Use several seeds, and run a few changes that should not matter, such as these, beside the one you test.

### Live runs on GPUs

**These are examples of single runs, not a promise.** All live figures in these guides are here, except the [first minutes after a start](#after-a-start), the [live comparison with ThunderAgent and Duru](compare-schedulers.md#cases-a-and-b) and the example in [Run a case on a cluster](run-a-case-on-a-cluster.md).

**Three versions of the scheduler appear here:**

- **Version 3** is this one, where [refused users keep their order](#refused-users-keep-their-order). Only case B has run on it.
- **Version 2** is the one before, with the changes for [tiers that take turns](#tiers-that-take-turns). All runs marked session scheduler without a number are version 2.
- **Version 1** is the one before version 2.

The policy classes had the same users (seed 59) and targets, in earlier runs.

#### Case A

Case A ran for 75 minutes on GB200 with DeepSeek-V4.1-Flash, on 16 GPUs: two prefill and two decode workers of four GPUs, and a Mooncake pool. It was set up with [these guides](run-a-case-on-a-cluster.md). The clients sent exact hints.

| Minutes 15-75 | Session scheduler | Policy classes |
| --- | --- | --- |
| `gold`, offered turns on time (goal 0.90) | 0.973 | 0.998 |
| `silver`, offered turns on time (goal 0.70) | 0.975 | 0.994 |
| Output on time, weighted 2, 1 and 0.5, tokens a second | 16,980 | 14,200 |
| All output, not weighted, tokens a second | 27,000 | 21,130 |
| Users with a wait of 10 minutes or more for a first token | 8.1%, all `bronze` | None |

- **Both met both goals.** The session scheduler gave 20% more weighted output, nearly all of it `bronze`. The policy classes had fewer late `gold` and `silver` turns, and no very long waits.
- **`gold` was lowest early on.** In minutes 15 to 40 it was at 0.964, against 0.999 for the policy classes.
- **Level with version 1,** which had 0.972, 0.973 and 16,910 on the same set-up. Every request got its end.
- **10.2% of the `bronze` users waited 10 minutes or more at least once,** against 9.8% on version 1. We have not measured how much this figure varies between runs.

**Do not compare output between the cases.** With the same users, case A gave about 7% more weighted output on the set-up of these guides than on our test set-up: 16,870 to 16,980 in three runs, against 15,740 to 16,000 in three, on different versions of the scheduler. The vLLM version is the likely cause, but other parts differ too, and we have not tested them one by one. Each table compares runs on one set-up.

#### Case A with a burst of silver users

The users of case A, seed 59, with many new `silver` users at minute 30. Both runs were on our own test set-up, not the one in these guides: the same GPUs and the same number of workers, but a development build of vLLM 0.35.0 in place of the release.

| Minutes | Session scheduler, `gold` / `silver` | Policy classes, `gold` / `silver` |
| --- | --- | --- |
| 15 to 75 | 0.961 / 0.947 | 0.995 / 0.839 |
| 30 to 35, the burst | 0.884 / 0.810 | 1.000 / 0.427 |
| 35 to 40 | 0.953 / 0.957 | 0.990 / 0.719 |

Weighted output on time was 17,160 tokens a second in minutes 15 to 75, against 15,150. **During the burst `gold` was below its goal on the session scheduler, and not on the policy classes,** which let `silver` wait instead. On version 1, `gold` had 0.851 in these five minutes, and the weighted output was 17,220.

Of the `bronze` users, 2.9% waited 10 minutes or more for a first token, against 6.5% on version 1. We have not measured how much this figure varies between runs.

#### Case B

Case B ran for 75 minutes on the same test set-up as the burst. The clients sent exact hints. The policy classes are Dynamo's own, without a session scheduler, on an earlier build.

Each cell has minutes 15 to 75, and then only the last 20 of them, 55 to 75. Version 1 and the policy classes had the same users, in earlier runs.

| Minutes 15-75 / 55-75 | Version 2 | Version 1 | Policy classes |
| --- | --- | --- | --- |
| `gold`, offered turns on time (goal 0.90) | 0.983 / 0.981 | 0.977 / 0.973 | 0.985 / 0.994 |
| `silver`, offered turns on time (goal 0.70) | 0.966 / 0.959 | 0.912 / 0.905 | 0.000 / 0.000 |
| `silver`, median time to first token (target 2 s) | 0.45 s / 0.48 s | 0.49 s / 0.53 s | 60 s / 78 s |
| New `silver` families that were never let in | 218 of 718 / 119 of 225 | 287 of 720 / 153 of 228 | None: policy classes refuse nobody |
| Output on time, weighted 2, 1 and 0.5, tokens a second | 24,730 / 23,220 | 23,480 / 22,560 | 7,760 / 7,610 |
| All output, not weighted, tokens a second | 23,110 / 21,960 | 23,000 / 21,980 | 21,670 / 19,560 |
| `bronze` output, tokens a second | 1,130 / 1,490 | 1,430 / 1,360 | not listed |
| `bronze` users with a wait of 10 minutes or more | 79% | 5% | not listed |

- **The session scheduler met both goals, also in the last 20 minutes.** Weighted output on time was 5% higher than on version 1, and total output the same.
- **`bronze` pays for it.** Its output was 21% lower over the hour. Its typical longest wait between two turns doubled, from 505 to 1,022 seconds, and 79% of its users waited 10 minutes or more at least once. The 5% of version 1 was one good run: in simulation it had 9% to 11% on three seeds and 86% on the fourth. The longest wait was shorter, 1,172 seconds against 1,427. To favor `bronze` more, see [A tier without a goal](#known-limits).
- **The gain for `silver` is probably real, the one in families let in is not shown.** Two runs with these changes had 0.971 and 0.966, against 0.912. The first ran a development build with `bronze` still on `share`, and without two of the changes. Runs of one version have differed by about 0.045 on this share, and by 44 to 81 on the count of families never let in.
- **We chose the settings of the policy classes.** `gold`, `silver` and `bronze` have a quantum of 8000, 2000 and 1000, and stop at a prefill load of 1.0, 0.95 and 0.85: see [`policy-classes.yaml`](../simulation/schedulers/policy-classes.yaml). The run also had a decode limit for each class, which the router ignores in disaggregated serving. Nobody else has reviewed these settings. Policy classes refuse nobody, so when `silver` does not fit, all its turns wait, 60 seconds in the median, and none is on time.
- **Do not compare the two output rows with each other.** The first counts only tokens of turns that were on time, and counts a `gold` token twice and a `bronze` token half. The second counts every token once.
- **The session scheduler keeps its promises to those it lets in by turning others away.** Read the on-time shares together with the families that were never let in.
- **One run does not show much.** Five earlier runs with these users, each with another version of the scheduler, gave `silver` 0.918, 0.888, 0.882, 0.927 and 0.919 in minutes 15 to 54. The last is version 1 in the table. Version 2 had 0.970. In simulation a tiny change of one setting moves case B by as much as those five differ: see [Where the numbers come from](#where-the-numbers-come-from).

**Version 3 beside version 2.** The same users, GPUs and vLLM build, one run each. The load client was a newer build on version 3, which changed names, the schedule's format and how it ranks tiers, not when it sends. The rows marked * count the whole run, and the others minutes 15 to 75:

| | Version 3 | Version 2 |
| --- | --- | --- |
| `gold`, offered turns on time (goal 0.90) | 0.983 | 0.983 |
| `silver`, offered turns on time (goal 0.70) | 0.968 | 0.966 |
| Output on time, weighted 2, 1 and 0.5, tokens a second | 24,830 | 24,730 |
| All output, not weighted, tokens a second | 23,240 | 23,110 |
| `bronze` output, tokens a second | 1,220 | 1,130 |
| New `silver` users, first try to first answer: middle / p90 / longest | 20 / 24 / 26 min | 11.5 / 39 / 64 min |
| New `silver` users that were never let in | 238 of 715 | 218 of 718 |
| Users with a wait of 10 minutes or more: `silver` / `bronze` | 43% / 5% | 26% / 79% |
| `silver` users that had to wait and were passed by a later one * | 555 of 1,205 (46%) | 1,030 of 1,206 (85%) |
| `silver` users that came before minute 45 and had no answer at minute 75 * | 0 | 100 |
| `silver` seats later than 1.1 times the 180 second limit * | 54, longest 217 s | 19, longest 222 s |

- **Order shares the wait, it does not make room.** About as many users never get in, and they are now the last ones to come. The middle wait is nearly twice as long, and the longest less than half. So more `silver` users wait 10 minutes or more.
- **The drop for `bronze` looks larger than it is.** The longest wait of the middle `bronze` user fell from 17 to 9.7 minutes, which is just under the line of 10.
- **Do not compare the users never let in with the [simulated counts](#refused-users-keep-their-order).** The live load ends after 75 minutes, and the simulated one after two hours.
- **More `silver` seats came late by this count, but about as many passed the limit itself:** 54 waited longer than 180 seconds, against 55. Nearly all late seats of both versions came in one burst, 11 to 13 minutes after the first users got a seat. On version 3 more of that burst ended just past the 198 seconds where this count starts. The burst is older than this change, and it is not fixed: see [A rush of new users](#a-rush-of-new-users). One run each does not settle it.
- **The differences in output and on-time shares are within what two runs of one version differ by.**

#### Case C

Case C has few `gold` and `silver` users, many `bronze` ones and a small KV pool. It ran for 75 minutes on the same test set-up as the burst and case B, with an 80 GB pool.

| Minutes 15-75 | Version 2 | Version 1 |
| --- | --- | --- |
| `gold`, offered turns on time (goal 0.90) | 0.950 | 0.949 |
| `silver`, offered turns on time (goal 0.70) | 0.947 | 0.937 |
| Output on time, weighted 2, 1 and 0.5, tokens a second | 15,320 | 15,230 |
| All output, not weighted, tokens a second | 24,250 | 24,240 |
| `bronze`, longest wait after the first answer, middle user / p90 / longest | 6 / 2,141 / 2,918 s | 9 / 1,678 / 3,798 s |
| `bronze` users told "full" and never served | 16 | 0 |

- **`gold`, `silver` and output are level** with version 1.
- **Taking turns did not shorten `bronze`'s long waits here.** The longest one is shorter, but the wait at p90 is longer.
- **New `bronze` users wait long on both versions.** Of those who came in minutes 15 to 75, 410 of 486 had no answer by minute 75, against 394 of 474. All but the 16 got one while the rest of the load finished.

[The scorer's guide](../scoring/README.md) explains the terms.
