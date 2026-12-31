// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! More long-lived families than seats, in a `cycle` tier: every family keeps getting turns.

use super::*;

/// The silver tier's wait limit, s.
const LIMIT_S: f64 = 600.0;
const CONTEXT: usize = 230;
/// The client of a family refused at the door tries again after this long.
const RETRY_S: u64 = 30;

/// A session that never leaves: a turn runs, the user pauses, the next turn comes.
struct Member {
    ctx: SessionContext,
    run_s: u64,
    pause_s: u64,
    n: u32,
    /// Its user leaves after this many turns, without saying so.
    leaves_after: Option<u32>,
    /// Its session ends, and says so, after this many turns. Another user's then begins.
    visit_turns: Option<u32>,
    phase: Phase,
    /// Its turns that ran, and the longest any waited once it was let in, s.
    turns: u32,
    longest_wait_s: u64,
}

enum Phase {
    /// Sends its next turn at this second.
    Pause(u64),
    /// Its turn waits in the router: since when, and when the router refuses it.
    Queued(u64, Option<Instant>),
    /// Its turn is on the engine until this second.
    Running(u64),
    Gone,
}

/// The decode worker, and the turns on it.
#[derive(Default)]
struct DecodeWorker(AtomicUsize);

impl crate::inputs::PoolView for DecodeWorker {
    fn snapshot(&self) -> PoolSnapshot {
        PoolSnapshot {
            hot_hbm_tokens: 1_000_000_000,
            total_hbm_tokens: 1_000_000_000,
            total_dram_tokens: 0,
            decode_workers: 1,
            decode_batch: None,
            decode_active: None,
            used_tokens: None,
        }
    }

    fn decode_rank_loads(&self) -> Vec<crate::inputs::DecodeRankLoad> {
        let turns = self.0.load(Ordering::Relaxed) as u64;
        vec![crate::inputs::DecodeRankLoad {
            worker: WorkerWithDpRank::new(1, 0),
            kv_tokens: None,
            slots: Some(512),
            classes: vec![(Some("standard".to_owned()), turns)],
        }]
    }
}

/// The router around the scheduler. It asks the gate about every queued turn when one arrives,
/// when one ends, and when the plugin asks it to.
struct Router {
    s: SessionScheduler,
    gate: Arc<dyn DispatchGate>,
    decode: Arc<DecodeWorker>,
    wakes: Arc<AtomicUsize>,
    /// Waiting members, in the order the gate is asked.
    queue: Vec<usize>,
    members: Vec<Member>,
    now_s: u64,
}

impl Router {
    fn new(c: SessionSchedulerConfig, members: Vec<Member>) -> Self {
        let decode = Arc::new(DecodeWorker::default());
        let inputs = Inputs {
            identity: Arc::new(test_identity()),
            hints: Arc::new(HeaderHints),
            pool: Arc::clone(&decode) as Arc<dyn crate::inputs::PoolView>,
            decode: Arc::default(),
            forward_passes: None,
            clock: Clock::tokio(),
            block_size: 16,
        };
        let s = SessionScheduler::new(c, inputs);
        let gate = s.dispatch_gate().unwrap();
        let wakes = wakes(gate.as_ref());
        Self {
            s,
            gate,
            decode,
            wakes,
            queue: Vec::new(),
            members,
            now_s: 0,
        }
    }

    fn request(&self, i: usize) -> String {
        format!("{i}-{}", self.members[i].n)
    }

    /// Ask the gate about every queued turn and send those it lets go, until it asks for no more.
    fn ask(&mut self) {
        loop {
            let seen = self.wakes.load(Ordering::Relaxed);
            for i in self.queue.clone() {
                let r = self.request(i);
                let m = &self.members[i];
                if is_hold(self.gate.check(&head(&r, &m.ctx))) {
                    continue;
                }
                self.gate.dispatched(&head(&r, &m.ctx), None);
                self.queue.retain(|q| *q != i);
                self.decode.0.fetch_add(1, Ordering::Relaxed);
                self.wait_so_far(i);
                let m = &mut self.members[i];
                m.phase = Phase::Running(self.now_s + m.run_s);
            }
            if seen == self.wakes.load(Ordering::Relaxed) {
                return;
            }
        }
    }

    fn wait_so_far(&mut self, i: usize) {
        let m = &mut self.members[i];
        if let Phase::Queued(since, _) = m.phase {
            m.longest_wait_s = m.longest_wait_s.max(self.now_s - since);
        }
    }

    /// Send member `i`'s turn. `since`: when it first waited, for one sent again.
    fn send(&mut self, i: usize, since: Option<u64>) {
        let m = &self.members[i];
        let last = m
            .visit_turns
            .is_some_and(|n| (m.turns + 1).is_multiple_of(n));
        let (r, mut ctx) = (self.request(i), m.ctx.clone());
        if last {
            let headers = Arc::new(ctx.agent_headers().clone());
            ctx = SessionContext::new(ctx.session_id().into(), None, Some(true), None)
                .with_agent_headers(headers);
        }
        self.members[i].phase = match try_offer(&mut self.s, &r, &ctx, CONTEXT) {
            Ok(sent) => {
                if !self.queue.contains(&i) {
                    self.queue.push(i);
                }
                Phase::Queued(since.unwrap_or(self.now_s), sent.due_at())
            }
            Err(_) => Phase::Pause(self.now_s + RETRY_S),
        };
    }

    async fn second(&mut self) {
        tokio::time::advance(Duration::from_secs(1)).await;
        self.now_s += 1;
        for i in 0..self.members.len() {
            let r = self.request(i);
            match self.members[i].phase {
                Phase::Running(until) if until <= self.now_s => {
                    finish(&mut self.s, &r, CONTEXT).await;
                    self.decode.0.fetch_sub(1, Ordering::Relaxed);
                    let m = &mut self.members[i];
                    m.turns += 1;
                    m.n += 1;
                    if m.visit_turns.is_some_and(|n| m.turns.is_multiple_of(n)) {
                        let id = format!("f{i}-visit{}", m.turns);
                        m.ctx = member(&id, None, m.run_s, m.pause_s, 0).ctx;
                    }
                    m.phase = if m.leaves_after == Some(m.turns) {
                        Phase::Gone
                    } else {
                        Phase::Pause(self.now_s + m.pause_s)
                    };
                }
                Phase::Pause(until) if until <= self.now_s => self.send(i, None),
                // Refused at its limit: the client sends it again, and it keeps its place.
                Phase::Queued(since, Some(due)) if due <= Instant::now() => {
                    refuse(&mut self.s, &r).await;
                    self.members[i].n += 1;
                    self.send(i, Some(since));
                }
                _ => continue,
            }
            self.ask();
        }
        self.s.tick();
        self.ask();
    }

    async fn run(&mut self, secs: u64) {
        for _ in 0..secs {
            self.second().await;
        }
        for i in 0..self.members.len() {
            self.wait_so_far(i);
        }
    }

    /// What happened, for a failed assertion: the longest wait of the median member and of the
    /// worst, the fewest and most turns, and the scheduler's rotations and holds.
    fn seen(&self) -> String {
        let sorted = |of: &dyn Fn(&Member) -> u64| {
            let mut v: Vec<u64> = self.members.iter().map(of).collect();
            v.sort_unstable();
            v
        };
        let waits = sorted(&|m| m.longest_wait_s);
        let turns = sorted(&|m| u64::from(m.turns));
        let stats = self.s.stats();
        let holds: Vec<_> = stats.holds.iter().map(|(why, h)| (why, h.held)).collect();
        format!(
            "longest wait {} s at the median and {} s at worst, turns {} to {}, {} without a turn, \
             seats {}, rotations {:?}, holds {holds:?}",
            waits[waits.len() / 2],
            waits[waits.len() - 1],
            turns[0],
            turns[turns.len() - 1],
            turns.iter().filter(|t| **t == 0).count(),
            seats(&self.s, "silver"),
            stats.rotations,
        )
    }

    /// Seats still held by families whose user left at least 10 minutes ago.
    fn seats_of_the_gone(&self) -> usize {
        let state = self.s.inner().state.lock();
        let holds = |m: &&Member| {
            matches!(m.phase, Phase::Gone)
                && state
                    .table
                    .get(&session_key(Some("silver"), m.ctx.session_id()))
                    .is_some_and(|x| {
                        let end = x.family_last_end.unwrap_or(x.arrived);
                        x.is_seated() && Instant::now() - end >= Duration::from_secs(600)
                    })
        };
        self.members.iter().filter(holds).count()
    }

    fn all_within_the_limit(&self) -> bool {
        self.all_within(LIMIT_S)
    }

    fn all_within(&self, limit_s: f64) -> bool {
        let ok = |m: &Member| m.longest_wait_s as f64 <= limit_s;
        self.members.iter().all(ok)
    }
}

/// A silver session (`parent`: its family's root) that says how long it will pause.
fn member(id: &str, parent: Option<&str>, run_s: u64, pause_s: u64, first_s: u64) -> Member {
    let mut h = BTreeMap::new();
    for k in ["x-dynamo-meta-tenant", "x-dynamo-meta-tenant-tier"] {
        h.insert(k.to_owned(), vec!["silver".to_owned()]);
    }
    let pause = vec![(1_000 * pause_s).to_string()];
    h.insert(crate::inputs::NEXT_REQUEST_HEADER.to_owned(), pause);
    Member {
        ctx: SessionContext::new(id.into(), parent.map(Into::into), None, None)
            .with_agent_headers(Arc::new(h)),
        run_s,
        pause_s,
        n: 0,
        leaves_after: None,
        visit_turns: None,
        phase: Phase::Pause(first_s),
        turns: 0,
        longest_wait_s: 0,
    }
}

/// `n` families whose turns run 20 s with pauses of 45 s: 3 in 10 seats have a turn running.
fn long_lived(n: u64) -> Vec<Member> {
    (0..n)
        .map(|i| member(&format!("f{i}"), None, 20, 45, 1 + 7 * i))
        .collect()
}

/// Silver cycles, and a decode worker meets the 40 ms target with up to `slots` turns.
fn cycle_config(slots: u32) -> SessionSchedulerConfig {
    let mut c = kv_only_tables();
    let cb = &mut c.admission.checks.compute_budget;
    cb.decode_headroom = 0.9;
    let table = cb.step_table.as_mut().unwrap();
    let batches: Vec<f64> = (0..9).map(|p| f64::from(1u32 << p)).collect();
    table.decode_context = vec![1.0, 1_000_000.0];
    let step_s = |b: &f64| [0.0359 / f64::from(slots) * b; 2];
    table.decode_s = batches.iter().flat_map(step_s).collect();
    table.decode_batch = batches;
    let f = &mut c.admission.fairness;
    let silver = f.within_tier.get_mut("silver").unwrap();
    silver.cycle_stops = Some(8);
    silver.min_seat_s = Some(120.0);
    silver.max_wait_between_turns_s = Some(LIMIT_S);
    f.wait_limit_s.insert("silver".to_owned(), LIMIT_S);
    c
}

/// [`cycle_config`] with the door on, and `limit_s` for every wait limit.
fn door_config(slots: u32, limit_s: f64) -> SessionSchedulerConfig {
    let mut c = cycle_config(slots);
    let f = &mut c.admission.fairness;
    f.within_tier
        .get_mut("silver")
        .unwrap()
        .max_wait_between_turns_s = Some(limit_s);
    f.wait_limit_s.insert("silver".to_owned(), limit_s);
    let tier = crate::config::RotationTier {
        max_cycle_wait_s: limit_s,
        keep_place_s: None,
    };
    let door = &mut c.admission.rotation_admission;
    door.tiers.insert("silver".to_owned(), tier);
    door.admit_below = 1.0;
    c
}

/// With 20 families for about 10 seats, all are back well within the limit.
#[tokio::test(start_paused = true)]
async fn a_few_long_lived_families_take_turns() {
    let mut r = Router::new(cycle_config(3), long_lived(20));
    r.run(2 * 3_600).await;
    assert!(r.all_within_the_limit(), "{}", r.seen());
}

/// The same load eight times as large. Seated turns now pass the gate every second or so.
#[tokio::test(start_paused = true)]
async fn many_long_lived_families_take_turns() {
    let mut r = Router::new(cycle_config(24), long_lived(160));
    r.run(2 * 3_600).await;
    assert!(r.all_within_the_limit(), "{}", r.seen());
}

/// The same with the door: a new family is let in only while the wait is within the limit, so
/// one that is let in gets its turn within it.
#[tokio::test(start_paused = true)]
async fn families_let_in_at_the_door_take_turns() {
    let mut r = Router::new(door_config(24, LIMIT_S), long_lived(240));
    r.run(2 * 3_600).await;
    assert!(r.all_within_the_limit(), "{}", r.seen());
}

/// Seats also free up by themselves, when a user's session ends. They serve the line too, so the
/// scheduler takes only the rest of what it needs.
#[tokio::test(start_paused = true)]
async fn seats_that_free_up_by_themselves_are_not_taken_again() {
    let mut all = long_lived(160);
    for (i, m) in all.iter_mut().enumerate() {
        m.visit_turns = Some(8 + i as u32 % 5);
    }
    let mut r = Router::new(cycle_config(24), all);
    r.run(2 * 3_600).await;
    assert!(r.all_within_the_limit(), "{}", r.seen());
    // About 770 sessions end. With those seats left out of the count it took 1,300.
    let taken: u64 = r.s.stats().rotations.values().sum();
    assert!(taken < 1_000, "{taken} seats taken; {}", r.seen());
}

/// Silver has one waiter held for seats and one seat at a stopping point. Another seated family's
/// turn goes just before the scheduler looks for a seat to give away.
#[tokio::test(start_paused = true)]
async fn a_seated_familys_turn_does_not_hide_that_a_waiter_needs_a_seat() {
    let mut config = kv_only();
    let silver = config.admission.fairness.within_tier.get_mut("silver");
    silver.unwrap().cycle_stops = Some(1);
    let mut s = scheduler(config, 1_000);
    let gate = s.dispatch_gate().unwrap();
    for id in ["a", "b", "c"] {
        seat_done(&mut s, gate.as_ref(), id, "silver", 300).await;
    }
    let w = ctx("w", "silver", false);
    offer(&mut s, "w-1", &w, 500);
    tokio::time::advance(Duration::from_secs(121)).await;
    let c = ctx("c", "silver", false);
    offer(&mut s, "c-2", &c, 300);
    assert!(is_hold(gate.check(&head("w-1", &w))), "no room");
    assert_eq!(gate.check(&head("c-2", &c)), go());
    pass(&s, 5).await;
    assert_eq!(paused(&s).len(), 1, "w still waits for a seat");
}

/// A waiter held because the decode workers are full needs a seat as much as one held by the live
/// cap: the seated families keep them full.
#[tokio::test(start_paused = true)]
async fn a_waiter_held_by_the_decode_check_gets_a_seat_rotated_out() {
    let mut r = Router::new(cycle_config(3), Vec::new());
    for id in ["a", "b", "c", "d"] {
        seat_done(&mut r.s, r.gate.as_ref(), id, "silver", CONTEXT).await;
    }
    for id in ["b", "c", "d"] {
        let x = ctx(id, "silver", false);
        let turn = format!("{id}-2");
        offer(&mut r.s, &turn, &x, CONTEXT);
        assert_eq!(r.gate.check(&head(&turn, &x)), go());
        r.gate.dispatched(&head(&turn, &x), None);
    }
    let w = ctx("w", "silver", false);
    offer(&mut r.s, "w-1", &w, CONTEXT);
    for _ in 0..80 {
        assert!(is_hold(r.gate.check(&head("w-1", &w))));
        pass(&r.s, 5).await;
    }
    assert_eq!(r.s.stats().holds["decode"].held, 1);
    assert_eq!(paused(&r.s), ["a"], "w waited 400 s, a is idle");
}

/// Running turns hold a late line: decode is full, whatever seats are given up. As many seats go as
/// the line needs, once, and then one per look. At the pace of the late line all of them would go,
/// and nobody would be seated for it.
#[tokio::test(start_paused = true)]
async fn a_late_line_that_decode_holds_does_not_empty_the_seats() {
    const LINE: usize = 12;
    const LOOKS: usize = 10;
    let mut r = Router::new(cycle_config(24), Vec::new());
    for i in 0..80 {
        let id = format!("f{i}");
        seat_done(&mut r.s, r.gate.as_ref(), &id, "silver", CONTEXT).await;
    }
    // Over the ITL target itself, so a family about to pass its limit is held too.
    for i in 0..28 {
        let (turn, x) = (format!("f{i}-2"), ctx(&format!("f{i}"), "silver", false));
        offer(&mut r.s, &turn, &x, CONTEXT);
        assert_eq!(r.gate.check(&head(&turn, &x)), go());
        r.gate.dispatched(&head(&turn, &x), None);
    }
    let line: Vec<_> = (0..LINE)
        .map(|i| (format!("w{i}-1"), ctx(&format!("w{i}"), "silver", false)))
        .collect();
    for (turn, x) in &line {
        offer(&mut r.s, turn, x, CONTEXT);
    }
    pass(&r.s, 540).await;
    for _ in 0..LOOKS {
        for (turn, x) in &line {
            assert!(is_hold(r.gate.check(&head(turn, x))));
        }
        pass(&r.s, 5).await;
    }
    let gone = paused(&r.s).len();
    assert!(gone >= LOOKS, "the line still gets seats: {gone}");
    assert!(
        gone <= LINE + LOOKS,
        "{gone} of 52 idle families lost their seat"
    );
}

/// Decode is at its limit: 24 turns, 36 ms a token against a target of 40. A family that is about to
/// pass its wait limit is seated all the same, but only up to the target itself: 26 turns.
#[tokio::test(start_paused = true)]
async fn a_family_about_to_pass_its_limit_may_use_the_decode_headroom() {
    let mut r = Router::new(cycle_config(24), Vec::new());
    for i in 0..24 {
        let (id, turn) = (format!("f{i}"), format!("f{i}-2"));
        seat_done(&mut r.s, r.gate.as_ref(), &id, "silver", CONTEXT).await;
        let x = ctx(&id, "silver", false);
        offer(&mut r.s, &turn, &x, CONTEXT);
        assert_eq!(r.gate.check(&head(&turn, &x)), go());
        r.gate.dispatched(&head(&turn, &x), None);
    }
    let line: Vec<_> = (0..4)
        .map(|i| (format!("w{i}-1"), ctx(&format!("w{i}"), "silver", false)))
        .collect();
    for (turn, x) in &line {
        offer(&mut r.s, turn, x, CONTEXT);
    }
    let goes = |r: &Router| {
        // Few of the seats run a turn on average, so the live cap has room.
        let mut state = r.s.inner().state.lock();
        state.set_duty_for_test("standard", 0.1);
        drop(state);
        let ask = |(turn, x): &(String, SessionContext)| {
            let went = r.gate.check(&head(turn, x)) == go();
            if went {
                r.gate.dispatched(&head(turn, x), None);
            }
            went
        };
        line.iter().map(ask).collect::<Vec<_>>()
    };
    pass(&r.s, 535).await;
    assert_eq!(goes(&r), [false; 4], "decode is at its limit");
    pass(&r.s, 5).await;
    assert_eq!(goes(&r), [true, true, false, false]);
}

/// Decode over its limit: 28 silver families run a turn each, and one is idle. Silver has no family
/// cap. A new family of the highest tier is held too: with it, more than 26 turns miss the target.
async fn decode_full_of_silver(c: impl FnOnce(&mut SessionSchedulerConfig)) -> Router {
    let mut config = cycle_config(24);
    let silver = config.admission.tenant_tiers.get_mut("silver").unwrap();
    silver.family_cap = Some(false);
    c(&mut config);
    let mut r = Router::new(config, Vec::new());
    for i in 0..29 {
        seat_done(
            &mut r.s,
            r.gate.as_ref(),
            &format!("f{i}"),
            "silver",
            CONTEXT,
        )
        .await;
    }
    for i in 0..28 {
        let (turn, x) = (format!("f{i}-2"), ctx(&format!("f{i}"), "silver", false));
        offer(&mut r.s, &turn, &x, CONTEXT);
        assert_eq!(r.gate.check(&head(&turn, &x)), go());
        r.gate.dispatched(&head(&turn, &x), None);
    }
    r
}

/// Decode holds a new gold family. Silver's sub-agents pass no decode check: they would take every
/// place that comes free, so they wait until gold has its seat.
#[tokio::test(start_paused = true)]
async fn a_lower_tiers_further_turns_wait_while_decode_holds_a_higher_tiers_family() {
    let mut r = decode_full_of_silver(|_| ()).await;
    let a = sub("f0:a", "f0", "silver");
    offer(&mut r.s, "a1", &a, CONTEXT);
    assert_eq!(r.gate.check(&head("a1", &a)), go(), "no higher tier waits");
    r.gate.dispatched(&head("a1", &a), None);

    let g = ctx("g", "gold", false);
    offer(&mut r.s, "g1", &g, CONTEXT);
    assert!(is_hold(r.gate.check(&head("g1", &g))));
    let b = sub("f1:b", "f1", "silver");
    offer(&mut r.s, "b1", &b, CONTEXT);
    assert!(is_hold(r.gate.check(&head("b1", &b))), "a new member");
    offer(&mut r.s, "a2", &a, CONTEXT);
    finish(&mut r.s, "a1", CONTEXT).await;
    assert!(is_hold(r.gate.check(&head("a2", &a))), "a member back");
    assert_eq!(r.s.stats().holds["higher_tier"].held, 2);
    let f = ctx("f28", "silver", false);
    offer(&mut r.s, "f28-2", &f, CONTEXT);
    assert_eq!(r.gate.check(&head("f28-2", &f)), go(), "its only turn");

    // Places come free: gold gets one, and then silver's sub-agents go on.
    for i in 0..4 {
        finish(&mut r.s, &format!("f{}-2", i + 10), CONTEXT).await;
    }
    assert!(is_hold(r.gate.check(&head("b1", &b))), "gold first");
    assert_eq!(r.gate.check(&head("g1", &g)), go());
    r.gate.dispatched(&head("g1", &g), None);
    assert_eq!(r.gate.check(&head("b1", &b)), go());
    assert_eq!(r.gate.check(&head("a2", &a)), go());
}

/// Decode is at its limit: 24 turns, 36 ms a token against a target of 40. A new family of the highest
/// tier is seated all the same, at once, up to the target itself: 26 turns. A family of a tier below it
/// waits. The policy's order says which tier is the highest.
#[tokio::test(start_paused = true)]
async fn a_new_family_of_the_highest_tier_uses_the_decode_headroom_at_once() {
    for order in [["gold", "silver", "bronze"], ["silver", "gold", "bronze"]] {
        let mut config = cycle_config(24);
        config.admission.fairness.tier_order = order.map(str::to_owned).to_vec();
        let mut r = Router::new(config, Vec::new());
        for i in 0..24 {
            let (id, turn) = (format!("f{i}"), format!("f{i}-2"));
            seat_done(&mut r.s, r.gate.as_ref(), &id, "silver", CONTEXT).await;
            let x = ctx(&id, "silver", false);
            offer(&mut r.s, &turn, &x, CONTEXT);
            r.gate.dispatched(&head(&turn, &x), None);
        }
        // Few of the seats run a turn on average, so the live cap has room.
        r.s.inner().state.lock().set_duty_for_test("standard", 0.1);
        let mut goes = |id: &str, tier: &str| {
            let (turn, x) = (format!("{id}-1"), ctx(id, tier, false));
            offer(&mut r.s, &turn, &x, CONTEXT);
            let went = r.gate.check(&head(&turn, &x)) == go();
            if went {
                r.gate.dispatched(&head(&turn, &x), None);
            }
            went
        };
        assert!(!goes("below", order[1]), "{} waits", order[1]);
        assert!(goes("a", order[0]), "{} goes at once", order[0]);
        assert!(goes("b", order[0]));
        assert!(!goes("c", order[0]), "not past the target");
    }
}

/// A gold family that waits all the time slows silver's further turns, and does not stop them.
#[tokio::test(start_paused = true)]
async fn a_higher_tier_that_always_waits_does_not_stop_the_tiers_below_it() {
    let mut r = decode_full_of_silver(|_| ()).await;
    let g = ctx("g", "gold", false);
    offer(&mut r.s, "g1", &g, CONTEXT);
    let a = sub("f0:a", "f0", "silver");
    for n in 0..5 {
        let turn = format!("a{n}");
        offer(&mut r.s, &turn, &a, CONTEXT);
        assert!(is_hold(r.gate.check(&head("g1", &g))));
        let DispatchDecision::Hold { until } = r.gate.check(&head(&turn, &a)) else {
            panic!("turn {n} went ahead of gold");
        };
        let ten_s = Instant::now() + Duration::from_secs(10);
        assert_eq!(until, Some(ten_s), "the router asks again at the bound");
        pass(&r.s, 9).await;
        assert!(is_hold(r.gate.check(&head(&turn, &a))));
        pass(&r.s, 1).await;
        assert_eq!(r.gate.check(&head(&turn, &a)), go());
        r.gate.dispatched(&head(&turn, &a), None);
        finish(&mut r.s, &turn, CONTEXT).await;
    }
}

/// The policy's order decides, not the names: with silver above gold, gold waits for nobody's turns.
/// And a family that is not held by decode, or has gone, holds nobody.
#[tokio::test(start_paused = true)]
async fn only_a_higher_tiers_family_that_decode_holds_now_goes_first() {
    let order = |c: &mut SessionSchedulerConfig| {
        c.admission.fairness.tier_order = ["silver", "gold", "bronze"].map(str::to_owned).to_vec();
    };
    let mut r = decode_full_of_silver(order).await;
    let g = ctx("g", "gold", false);
    offer(&mut r.s, "g1", &g, CONTEXT);
    assert!(is_hold(r.gate.check(&head("g1", &g))));
    let a = sub("f0:a", "f0", "silver");
    offer(&mut r.s, "a1", &a, CONTEXT);
    assert_eq!(r.gate.check(&head("a1", &a)), go());

    let mut r = decode_full_of_silver(|_| ()).await;
    offer(&mut r.s, "g1", &g, CONTEXT);
    assert!(is_hold(r.gate.check(&head("g1", &g))));
    offer(&mut r.s, "a1", &a, CONTEXT);
    assert!(is_hold(r.gate.check(&head("a1", &a))));
    refuse(&mut r.s, "g1").await;
    assert_eq!(r.gate.check(&head("a1", &a)), go(), "gold is away");
}

/// `a` left 20 minutes ago; its last turn said it would pause 45 s. `b` paused a second ago. The
/// waiter gets the seat of `a`: nobody misses it.
#[tokio::test(start_paused = true)]
async fn the_seat_of_a_user_who_has_gone_is_given_away_first() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let turn = async |s: &mut SessionScheduler, id: &str, n: u32| {
        let x = member(id, None, 0, 45, 0).ctx;
        let r = format!("{id}-{n}");
        offer(s, &r, &x, 400);
        assert_eq!(gate.check(&head(&r, &x)), go());
        gate.dispatched(&head(&r, &x), None);
        finish(s, &r, 400).await;
    };
    turn(&mut s, "b", 1).await;
    turn(&mut s, "a", 1).await;
    let w = ctx("w", "silver", false);
    pass(&s, 800).await;
    offer(&mut s, "w-1", &w, 400);
    let give_up = Instant::now() + Duration::from_secs(600);
    while paused(&s).is_empty() && Instant::now() < give_up {
        turn(&mut s, "b", 2).await;
        assert!(is_hold(gate.check(&head("w-1", &w))));
        pass(&s, 10).await;
    }
    assert_eq!(paused(&s), ["a"]);
}

/// As with the door, and one family in four leaves after five turns.
#[tokio::test(start_paused = true)]
async fn users_who_have_gone_do_not_keep_seats_from_waiters() {
    let mut all = long_lived(240);
    for m in all.iter_mut().step_by(4) {
        m.leaves_after = Some(5);
    }
    let mut r = Router::new(door_config(24, LIMIT_S), all);
    r.run(2 * 3_600).await;
    let held = r.seats_of_the_gone();
    assert_eq!(held, 0, "seats held by users who left; {}", r.seen());
}

/// Families that pause for a second only never reach a stopping point by their pauses. Their
/// `max_requests` (64) makes one every 12 minutes, and a waiter gets a seat there.
#[tokio::test(start_paused = true)]
async fn families_that_never_pause_give_up_their_seats() {
    let busy = |i: u64| member(&format!("f{i}"), None, 10, 1, 1 + i);
    let mut r = Router::new(cycle_config(6), (0..12).map(busy).collect());
    r.run(2 * 3_600).await;
    assert!(r.members.iter().all(|m| m.turns > 0), "{}", r.seen());
}

/// A family that sends its next turn the moment the last one ends is at a stopping point for that
/// moment only, every `max_requests` turns. A waiter gets its seat then, not at the next look.
#[tokio::test(start_paused = true)]
async fn a_family_that_never_pauses_gives_up_its_seat_at_max_requests() {
    let mut config = kv_only();
    config.admission.fairness.max_requests = 4;
    let mut s = scheduler(config, 1_000);
    let gate = s.dispatch_gate().unwrap();
    let busy = ctx("busy", "silver", false);
    let w = ctx("w", "silver", false);
    for n in 0..400 {
        let turn = format!("busy-{n}");
        offer(&mut s, &turn, &busy, 600);
        if is_hold(gate.check(&head(&turn, &busy))) {
            break;
        }
        gate.dispatched(&head(&turn, &busy), None);
        if n == 0 {
            offer(&mut s, "w-1", &w, 600);
        }
        assert!(is_hold(gate.check(&head("w-1", &w))));
        pass(&s, 7).await;
        finish(&mut s, &turn, 600).await;
    }
    assert_eq!(
        paused(&s),
        Vec::<String>::new(),
        "it waits for a seat again"
    );
    let stats = s.stats();
    assert_eq!(
        stats.rotations.get("slice"),
        Some(&1),
        "{:?}",
        stats.rotations
    );
    assert_eq!(gate.check(&head("w-1", &w)), go());
}

/// 100 families too many for about 180 seats, and a limit of 3 minutes: a seat has to change hands
/// every 2 s, more often than the scheduler looks. A seat is given up only at a stopping point, so
/// a few wait up to 10 % longer.
#[tokio::test(start_paused = true)]
async fn the_pace_grows_with_the_line_and_a_short_limit() {
    let mut c = door_config(60, 180.0);
    c.admission.rotation_admission.tiers.clear();
    let mut r = Router::new(c, long_lived(280));
    r.run(2 * 3_600).await;
    assert!(r.all_within(1.1 * 180.0), "{}", r.seen());
}
