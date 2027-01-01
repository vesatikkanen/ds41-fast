//! `DS41_WAITLIST`: eligible requests can wait for a slot or for active KV reservations to be released.
//!
//! Only the driver thread touches the list. The thread of each request waits for its answer as before and watches its client.
//! Nothing is sent to the client before the engine has taken the request, so a refusal after the wait is still a plain 503 or 529.

use crate::{env_u32, ffi, max_http_connections, think_budget::Constraint, SubmitJob, SubmitReply};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Upper ceiling on concurrently running requests (`ds41::kMaxSlots`).
const MAX_RUNNING: u32 = 128;

/// Mirrors C++ `ds41::ctrl::resolve_max_active_requests`:
/// when `DS41_MAX_ACTIVE_REQUESTS` is unset, `0`, non-positive, or malformed, defaults to
/// `max_slots.min(MAX_RUNNING)` on all world sizes (1..=4). An explicit positive value caps
/// active concurrency up to `max_slots.min(MAX_RUNNING)`.
/// Trims leading C-locale ASCII whitespace to match C++ `std::strtol` (trailing garbage/space rejected).
pub fn resolve_max_running_for_world(max_slots: u32, _world_size: u32, env_override: Option<&str>) -> u32 {
    let slots = max_slots.min(MAX_RUNNING);
    let Some(raw) = env_override else { return slots; };
    let trimmed = raw.trim_start_matches([' ', '\t', '\n', '\r', '\x0b', '\x0c']);
    let Ok(val) = trimmed.parse::<i64>() else { return slots; };
    if val <= 0 {
        return slots;
    }
    slots.min((val as u64).min(MAX_RUNNING as u64) as u32)
}

#[cfg(test)]
pub fn resolve_max_running(max_slots: u32, env_override: Option<&str>) -> u32 {
    resolve_max_running_for_world(max_slots, 4, env_override)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    /// 0 = no list.
    pub requests: usize,
    pub bytes: usize,
    pub wait: Duration,
    pub running: u32,
    /// Prompt and answer together. A longer request never gets a place.
    pub tokens: usize,
}

impl Limits {
    #[allow(dead_code)]
    pub fn from_env(info: &ffi::Ds41EngineInfo) -> Self {
        Self::from_env_for_world(info, 4)
    }

    pub fn from_env_for_world(info: &ffi::Ds41EngineInfo, world_size: u32) -> Self {
        Self::from_env_with_world(
            info,
            world_size,
            env_u32("DS41_WAITLIST", 0),
            env_u32("DS41_WAITLIST_MIB", 128),
            env_u32("DS41_WAITLIST_SECS", 45),
            std::env::var("DS41_MAX_ACTIVE_REQUESTS").ok().as_deref(),
        )
    }

    #[cfg(test)]
    fn from_env_with(
        info: &ffi::Ds41EngineInfo,
        requests: u32,
        mib: u32,
        secs: u32,
        max_active_env: Option<&str>,
    ) -> Self {
        Self::from_env_with_world(info, 4, requests, mib, secs, max_active_env)
    }

    fn from_env_with_world(
        info: &ffi::Ds41EngineInfo,
        world_size: u32,
        requests: u32,
        mib: u32,
        secs: u32,
        max_active_env: Option<&str>,
    ) -> Self {
        let mut lim = Self::new(info, requests, mib, secs);
        lim.running = resolve_max_running_for_world(info.max_slots, world_size, max_active_env);
        lim
    }

    pub fn new(info: &ffi::Ds41EngineInfo, requests: u32, mib: u32, secs: u32) -> Self {
        let longest = |limit: u32| if limit == 0 { usize::MAX } else { limit as usize };
        Self {
            // Each one keeps its connection. The other half is for running requests, /health and /metrics.
            requests: (requests as usize).min(max_http_connections(info.max_slots) / 2),
            bytes: (mib as usize) << 20,
            wait: Duration::from_secs(secs.into()),
            running: info.max_slots.min(MAX_RUNNING),
            tokens: longest(info.kv_pool_tokens).min(longest(info.max_model_len)),
        }
    }
}

/// How often the list looks for clients that left and requests that waited too long. In between only a free place counts.
const SWEEP: Duration = Duration::from_millis(250);

/// What the list has to know about the HTTP request behind a job.
#[derive(Default)]
pub struct Client {
    /// Its size: the thread that waits still has parts of it, for example the stop strings. And `also_holds`.
    pub bytes: usize,
    /// To see whether the client is still there. Without it the request does not wait.
    pub socket: Option<TcpStream>,
    /// The request has been in the list and has not started yet.
    waited: Arc<AtomicBool>,
    /// The engine had no place for this job, and it is tried again.
    pub refused: bool,
}

impl Client {
    pub fn new(bytes: usize, socket: &TcpStream) -> Self {
        Self { bytes, socket: socket.try_clone().ok(), ..Self::default() }
    }

    /// What a stop of the server says to a request that has not started: one that waited for a place can come again (503).
    pub fn stopped_rc(&self) -> i32 {
        if self.refused || self.waited.load(Ordering::Relaxed) { ffi::DS41_ERR_ADMISSION } else { ffi::DS41_ERR_INTERNAL }
    }

    fn has_left(&self) -> bool {
        self.socket.as_ref().is_some_and(crate::peer_closed_shared)
    }
}

thread_local! {
    /// Each HTTP thread serves one request.
    static CLIENT: RefCell<Client> = RefCell::default();
}

pub fn set_client(client: Client) {
    CLIENT.with(|c| *c.borrow_mut() = client);
}

/// For a job of this thread. A picture can make several jobs of one request, so the thread keeps its own.
pub fn client() -> Client {
    CLIENT.with(|c| {
        let c = c.borrow();
        Client { bytes: c.bytes, socket: c.socket.as_ref().and_then(|s| s.try_clone().ok()), waited: Arc::clone(&c.waited), refused: false }
    })
}

/// The request of this thread was in the list, and now the engine asked for its picture.
#[cfg(test)]
pub fn set_waited() {
    CLIENT.with(|c| c.borrow().waited.store(true, Ordering::Relaxed));
}

/// The request of this thread keeps `bytes` more, for example its input for the store.
pub fn also_holds(bytes: usize) {
    CLIENT.with(|c| c.borrow_mut().bytes += bytes);
}

/// The request of this thread keeps more in memory than the list can count.
pub fn never_wait() {
    CLIENT.with(|c| c.borrow_mut().socket = None);
}

/// What the HTTP threads see of the list.
#[derive(Default)]
pub struct Shared {
    /// There is a list at all.
    pub on: bool,
    /// The server stops: nobody waits any more.
    pub closed: AtomicBool,
    requests: AtomicU64,
    bytes: AtomicU64,
    started: AtomicU64,
    full: AtomicU64,
    expired: AtomicU64,
    left: AtomicU64,
}

impl Shared {
    pub fn prometheus(&self) -> String {
        if !self.on {
            return String::new();
        }
        let n = |v: &AtomicU64| v.load(Ordering::Acquire);
        format!(
            "# TYPE ds41_waitlist_requests gauge\nds41_waitlist_requests {}\n\
             # TYPE ds41_waitlist_bytes gauge\nds41_waitlist_bytes {}\n\
             # TYPE ds41_waitlist_total counter\n\
             ds41_waitlist_total{{outcome=\"started\"}} {}\n\
             ds41_waitlist_total{{outcome=\"full\"}} {}\n\
             ds41_waitlist_total{{outcome=\"expired\"}} {}\n\
             ds41_waitlist_total{{outcome=\"left\"}} {}\n",
            n(&self.requests), n(&self.bytes), n(&self.started), n(&self.full), n(&self.expired), n(&self.left),
        )
    }
}

pub struct WaitList {
    limits: Limits,
    jobs: VecDeque<SubmitJob>, // by arrival
    bypass: Option<(u64, usize)>, // oldest blocked request and number of passes
    bytes: usize,
    next_sweep: Instant,
    shared: Arc<Shared>,
}

impl WaitList {
    pub fn new(limits: Limits) -> Self {
        let shared = Arc::new(Shared { on: limits.requests > 0, ..Shared::default() });
        Self { limits, bypass: None, jobs: VecDeque::new(), bytes: 0, next_sweep: Instant::now(), shared }
    }

    pub fn shared(&self) -> Arc<Shared> {
        Arc::clone(&self.shared)
    }

    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    /// Whether a running place is free. Internal requests of the engine count, so only the engine knows.
    pub fn place_free(&self, engine: &ffi::Ds41Metrics) -> bool {
        engine.active_slots < self.limits.running
    }

    /// Whether this request can start at all once a place is free. If not, the engine says at once why.
    pub fn may_hold(&self, job: &SubmitJob) -> bool {
        self.limits.requests > 0
            && !self.shared.closed.load(Ordering::Acquire)
            && job.arrived.is_some()
            && job.client.socket.is_some()
            && !job.grammar.as_ref().is_some_and(Constraint::has_schema) // nobody counts the memory of a compiled schema
            && job.kv_tokens() <= self.limits.tokens
    }

    /// Takes a request in, by arrival: one with a picture comes back here if the engine had to ask for its pixels.
    /// One for which there is no room is refused, also if it was here before.
    pub fn push(&mut self, job: SubmitJob) {
        let bytes = bytes(&job);
        if self.jobs.len() >= self.limits.requests || bytes > self.limits.bytes - self.bytes {
            self.shared.full.fetch_add(1, Ordering::Relaxed);
            refuse(job);
            return;
        }
        job.client.waited.store(true, Ordering::Relaxed);
        self.bytes += bytes;
        let at = self.jobs.partition_point(|j| j.arrived <= job.arrived);
        self.jobs.insert(at, job);
        self.publish();
    }

    #[cfg(test)]
    fn pop(&mut self) -> Option<SubmitJob> {
        self.pop_ready(usize::MAX)
    }

    /// Keep FIFO except for bounded backfill under temporary KV pressure.
    /// No repeated FFI submits while the same reservations are still held.
    pub fn pop_ready(&mut self, free: usize) -> Option<SubmitJob> {
        const MAX_BYPASS: usize = 2;
        let head = self.jobs.front()?;
        let index = if head.kv_tokens() <= free {
            self.bypass = None;
            0
        } else {
            let id = head.params.request_id;
            let passes = self.bypass.filter(|p| p.0 == id).map_or(0, |p| p.1);
            if passes >= MAX_BYPASS { return None; }
            let at = self.jobs.iter().position(|j| j.kv_tokens() <= free)?;
            self.bypass = Some((id, passes + 1));
            at
        };
        let job = self.jobs.remove(index)?;
        self.bytes -= bytes(&job);
        self.publish();
        Some(job)
    }

    /// Every request passes here right before the engine gets it. One that waited may be too late, also if it left the list in
    /// time and then had to read its picture again. Such a one is answered.
    pub fn may_start(&self, job: SubmitJob) -> Option<SubmitJob> {
        if !job.client.waited.load(Ordering::Relaxed) {
            return Some(job);
        }
        let left = job.cancelled.load(Ordering::SeqCst) || job.client.has_left();
        self.keep(job, left, Instant::now())
    }

    /// The engine has taken the request.
    pub fn started(&self, job: &SubmitJob) {
        if job.client.waited.swap(false, Ordering::Relaxed) {
            self.shared.started.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Four times a second: drops those whose client has left and refuses those that waited too long, or all if the server stops.
    pub fn sweep(&mut self) {
        let now = Instant::now();
        if self.jobs.is_empty() || now < self.next_sweep {
            return;
        }
        self.next_sweep = now + SWEEP;
        let mut dropped: Vec<(SubmitJob, i32)> = Vec::new();
        for job in std::mem::take(&mut self.jobs) {
            let left = job.cancelled.load(Ordering::SeqCst); // its own thread looks at the connection
            self.bytes -= bytes(&job);
            if let Some(rc) = self.drop_reason(&job, left, now) {
                dropped.push((job, rc));
            } else {
                self.bytes += bytes(&job);
                self.jobs.push_back(job);
            }
        }
        self.publish();
        for (job, rc) in dropped {
            fail(job, rc);
        }
    }

    /// Returns the failure code if `job` must be dropped (updating its outcome counter), or `None` if it may still start.
    fn drop_reason(&self, job: &SubmitJob, left: bool, now: Instant) -> Option<i32> {
        let closed = self.shared.closed.load(Ordering::Acquire);
        if left {
            self.shared.left.fetch_add(1, Ordering::Release);
            Some(ffi::DS41_ERR_CANCELLED)
        } else if closed {
            Some(ffi::DS41_ERR_ADMISSION)
        } else if job.arrived.is_some_and(|t| now.saturating_duration_since(t) >= self.limits.wait) {
            self.shared.expired.fetch_add(1, Ordering::Release);
            Some(ffi::DS41_ERR_ADMISSION)
        } else {
            None
        }
    }

    /// Gives the job back if it may still start. Otherwise it is counted and answered.
    fn keep(&self, job: SubmitJob, left: bool, now: Instant) -> Option<SubmitJob> {
        if let Some(rc) = self.drop_reason(&job, left, now) {
            fail(job, rc);
            None
        } else {
            Some(job)
        }
    }

    /// Answers everybody with an error of the engine.
    /// Publishes zeroed gauges BEFORE waking waiting threads so readers never observe stale counts.
    pub fn fail_all(&mut self, rc: i32) {
        let jobs = std::mem::take(&mut self.jobs);
        self.bytes = 0;
        self.publish();
        for job in jobs {
            fail(job, rc);
        }
    }

    fn publish(&self) {
        self.shared.requests.store(self.jobs.len() as u64, Ordering::Release);
        self.shared.bytes.store(self.bytes as u64, Ordering::Release);
    }
}

impl Drop for WaitList {
    fn drop(&mut self) {
        let jobs = std::mem::take(&mut self.jobs);
        self.bytes = 0;
        self.publish();
        drop(jobs); // the other ends of their channels see that no answer comes only after gauges are 0
    }
}

fn fail(mut job: SubmitJob, rc: i32) {
    let reply = SubmitReply::failed(rc, &mut job);
    let _ = job.reply_rc.send(reply);
}

/// The same answer as without a list: all places are taken.
fn refuse(job: SubmitJob) {
    fail(job, ffi::DS41_ERR_ADMISSION);
}

fn bytes(job: &SubmitJob) -> usize {
    job.client.bytes + std::mem::size_of_val(job.prompt_ids.as_slice()) + job.images.iter().map(|i| i.held_bytes()).sum::<usize>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{sync_channel, Receiver};

    fn job(tokens: usize, arrived: Instant) -> (SubmitJob, Receiver<SubmitReply>) {
        let (reply_rc, reply) = sync_channel(1);
        let params = ffi::Ds41ReqParams {
            request_id: 1, seed: 1, temperature: 0.0, top_p: 1.0, top_k: 0, max_tokens: 1, reasoning_effort: 0, thinking_mode: 0,
        };
        let job = SubmitJob {
            params, prompt_ids: vec![0; tokens], images: Vec::new(), opts: Default::default(), grammar: None,
            cancelled: Arc::default(), reply_rc, tok_tx: crate::StepSender::new(Arc::default(), 1).0, reserve: Arc::default(), queued_at: None,
            arrived: Some(arrived), client: Client::default(),
        };
        (job, reply)
    }

    fn list(requests: usize, bytes: usize, wait: Duration) -> WaitList {
        WaitList::new(Limits { requests, bytes, wait, running: 1, tokens: 1000 })
    }

    const MINUTE: Duration = Duration::from_secs(60);

    #[test]
    fn who_gave_up_does_not_come_back_to_the_inbox() {
        let mut inbox = crate::DriverInbox::default();
        let (count, now) = (AtomicU64::new(3), Instant::now());
        let (mut taken, replies): (VecDeque<_>, Vec<_>) = [10, 20, 30].map(|n| job(n, now)).into_iter().unzip();
        inbox.submits.push_back(job(40, now).0);
        taken[1].cancelled.store(true, Ordering::Release);
        inbox.return_submits(&mut taken, &count);
        assert_eq!(inbox.submits.iter().map(|j| j.prompt_ids.len()).collect::<Vec<_>>(), [10, 30, 40]);
        assert_eq!((taken.len(), count.into_inner()), (0, 3));
        let answers = replies.iter().map(|r| r.try_recv().ok().map(|a| a.rc)).collect::<Vec<_>>();
        assert_eq!(answers, [None, Some(ffi::DS41_ERR_CANCELLED), None]);
    }

    #[test]
    fn a_returning_request_keeps_its_turn_but_never_pushes_others_out() {
        let mut list = list(3, 400, MINUTE);
        let t = Instant::now();
        let after = |ms| t + Duration::from_millis(ms);
        let (a, _a) = job(40, after(2));
        let (b, b_reply) = job(10, after(3));
        list.push(a);
        list.push(b);
        // It was here first, and now its pixels are too much for what is left, or for the whole list.
        for tokens in [51, 101] {
            let (back, reply) = job(tokens, after(1));
            list.push(back);
            assert_eq!(reply.try_recv().unwrap().rc, ffi::DS41_ERR_ADMISSION);
        }
        let (back, _back) = job(50, after(1));
        list.push(back);
        assert_eq!((list.jobs.len(), list.bytes), (3, 400));
        let (more, more_reply) = job(0, after(4));
        list.push(more);
        assert_eq!(more_reply.try_recv().unwrap().rc, ffi::DS41_ERR_ADMISSION);
        assert!(b_reply.try_recv().is_err());
        for ms in 1..=3 {
            assert_eq!(list.pop().unwrap().arrived, Some(after(ms)));
        }
        assert!(list.is_empty() && list.bytes == 0);
    }

    #[test]
    fn the_whole_request_counts() {
        let mut list = list(3, 1000, MINUTE);
        let (mut long_stop, reply) = job(1, Instant::now());
        long_stop.client.bytes = 997;
        list.push(long_stop);
        assert_eq!(reply.try_recv().unwrap().rc, ffi::DS41_ERR_ADMISSION);
    }

    #[test]
    fn nobody_starts_after_hanging_up_or_after_the_time_or_the_stop() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let connect = || {
            let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            (client, listener.accept().unwrap().0)
        };
        let mut list = list(9, 1000, MINUTE);
        let now = Instant::now();
        let ((leaves, left), (stays, stayed)) = (connect(), connect());
        let (mut a, a_reply) = job(1, now);
        let (mut b, b_reply) = job(1, now);
        a.client.socket = Some(left);
        b.client.socket = Some(stayed);
        list.push(a);
        list.push(b);
        // Nobody has looked at the connection since the client closed it.
        drop(leaves);
        while !list.jobs[0].client.has_left() {
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut next = || {
            let job = list.pop()?;
            list.may_start(job)
        };
        assert!(next().is_none());
        let next = next().unwrap();
        assert!(next.client.socket.is_some() && list.is_empty());
        assert_eq!(a_reply.try_recv().unwrap().rc, ffi::DS41_ERR_CANCELLED);
        // It left the list in time, reads its picture again and is too late then.
        let late = SubmitJob { arrived: now.checked_sub(MINUTE), ..next };
        assert!(list.may_start(late).is_none());
        assert_eq!(b_reply.try_recv().unwrap().rc, ffi::DS41_ERR_ADMISSION);
        // Only what the engine takes counts as started.
        let (taken, _taken) = job(1, now);
        list.push(taken);
        let taken = list.pop().and_then(|j| list.may_start(j)).unwrap();
        assert_eq!(list.shared.started.load(Ordering::Relaxed), 0);
        list.started(&taken);
        list.started(&taken);
        let (c, c_reply) = job(1, now);
        list.push(c);
        list.shared.closed.store(true, Ordering::Release);
        assert!(list.pop().and_then(|j| list.may_start(j)).is_none());
        // One that never waited has no time limit of the list.
        assert!(list.may_start(job(1, now).0).is_some());
        assert_eq!(c_reply.try_recv().unwrap().rc, ffi::DS41_ERR_ADMISSION);
        let count = |v: &AtomicU64| v.load(Ordering::Relaxed);
        assert_eq!([&list.shared.started, &list.shared.left, &list.shared.expired].map(count), [1, 1, 1]);
        drop(stays);
    }

    #[test]
    fn the_list_leaves_half_of_the_connections() {
        let info = |max_slots| ffi::Ds41EngineInfo { max_slots, ..unsafe { std::mem::zeroed() } };
        assert_eq!(Limits::new(&info(16), 5000, 1, 1).requests, 128);
        assert_eq!(Limits::new(&info(64), 100, 1, 1).requests, 100);
        assert_eq!((Limits::new(&info(16), 1, 1, 1).running, Limits::new(&info(128), 1, 1, 1).running), (16, 128));
    }

    #[test]
    fn max_running_couples_to_max_slots_and_respects_override() {
        assert_eq!(resolve_max_running(32, None), 32);
        assert_eq!(resolve_max_running(64, None), 64);
        assert_eq!(resolve_max_running(128, None), 128);
        assert_eq!(resolve_max_running(256, None), 128);
        assert_eq!(resolve_max_running(128, Some("")), 128);
        assert_eq!(resolve_max_running(128, Some("0")), 128);
        assert_eq!(resolve_max_running(128, Some("-1")), 128);
        assert_eq!(resolve_max_running(128, Some("abc")), 128);
        assert_eq!(resolve_max_running(128, Some("64")), 64);
        assert_eq!(resolve_max_running(128, Some("96")), 96);
        assert_eq!(resolve_max_running(128, Some("128")), 128);
        assert_eq!(resolve_max_running(128, Some("256")), 128);
        assert_eq!(resolve_max_running(64, Some("128")), 64);
        assert_eq!(resolve_max_running(64, Some("32")), 32);
        assert_eq!(resolve_max_running(128, Some("1")), 1);
        // C++ std::strtol parity: leading ASCII whitespace accepted, trailing whitespace rejected, '+' accepted.
        assert_eq!(resolve_max_running(128, Some(" 64")), 64);
        assert_eq!(resolve_max_running(128, Some("\t64")), 64);
        assert_eq!(resolve_max_running(128, Some("+64")), 64);
        assert_eq!(resolve_max_running(128, Some("64 ")), 128);
        assert_eq!(resolve_max_running(128, Some("65abc")), 128);
        // Limits::from_env_with wiring matches resolve_max_running.
        let info128 = ffi::Ds41EngineInfo { max_slots: 128, ..unsafe { std::mem::zeroed() } };
        assert_eq!(Limits::from_env_with(&info128, 32, 128, 45, None).running, 128);
        assert_eq!(Limits::from_env_with(&info128, 32, 128, 45, Some("64")).running, 64);
        assert_eq!(Limits::from_env_with(&info128, 32, 128, 45, Some(" 96")).running, 96);

        // Single-rank (world_size == 1) couples directly to max_slots and defaults DS41_WAITLIST=0,
        // matching W in {2, 3, 4}, while explicit DS41_MAX_ACTIVE_REQUESTS and DS41_WAITLIST still apply.
        assert_eq!(resolve_max_running_for_world(16, 1, None), 16);
        assert_eq!(resolve_max_running_for_world(16, 1, Some("")), 16);
        assert_eq!(resolve_max_running_for_world(16, 1, Some("0")), 16);
        assert_eq!(resolve_max_running_for_world(16, 1, Some("-2")), 16);
        assert_eq!(resolve_max_running_for_world(16, 1, Some("abc")), 16);
        assert_eq!(resolve_max_running_for_world(2, 1, None), 2);
        assert_eq!(resolve_max_running_for_world(16, 1, Some("4")), 4);
        assert_eq!(resolve_max_running_for_world(16, 1, Some("8")), 8);
        assert_eq!(resolve_max_running_for_world(16, 1, Some("16")), 16);
        assert_eq!(resolve_max_running_for_world(16, 1, Some("32")), 16);
        assert_eq!(resolve_max_running_for_world(16, 2, None), 16);
        assert_eq!(resolve_max_running_for_world(64, 3, None), 64);
        assert_eq!(resolve_max_running_for_world(128, 4, None), 128);

        let info16 = ffi::Ds41EngineInfo { max_slots: 16, ..unsafe { std::mem::zeroed() } };
        let tp1_default = Limits::from_env_with_world(&info16, 1, 0, 128, 45, None);
        assert_eq!(tp1_default.running, 16);
        assert_eq!(tp1_default.requests, 0);
        assert_eq!(tp1_default.wait, Duration::from_secs(45));
        let tp1_override = Limits::from_env_with_world(&info16, 1, 64, 128, 300, Some("4"));
        assert_eq!(tp1_override.running, 4);
        assert_eq!(tp1_override.requests, 64);
        assert_eq!(tp1_override.wait, Duration::from_secs(300));
    }

    #[test]
    fn fail_all_and_sweep_publish_zero_before_waking_waiters() {
        let now = Instant::now();
        for _ in 0..32 {
            let mut wl = list(8, 4096, MINUTE);
            let shared = wl.shared();
            let mut rxs = Vec::new();
            for _ in 0..5 {
                let (j, rx) = job(16, now);
                wl.push(j);
                rxs.push(rx);
            }
            assert_eq!(shared.requests.load(Ordering::Acquire), 5);
            std::thread::scope(|s| {
                let handles: Vec<_> = rxs
                    .into_iter()
                    .map(|rx| {
                        let sh = Arc::clone(&shared);
                        s.spawn(move || {
                            let reply = rx.recv().unwrap();
                            assert_eq!(reply.rc, ffi::DS41_ERR_INTERNAL);
                            // The instant a waiter observes the failure, gauges must already be zeroed.
                            assert_eq!(sh.requests.load(Ordering::Acquire), 0);
                            assert_eq!(sh.bytes.load(Ordering::Acquire), 0);
                        })
                    })
                    .collect();
                wl.fail_all(ffi::DS41_ERR_INTERNAL);
                for h in handles {
                    h.join().unwrap();
                }
            });
        }

        // Same invariant on sweep() when waiters expire or close.
        let mut wl = list(8, 4096, Duration::ZERO);
        let shared = wl.shared();
        let (j, rx) = job(16, now);
        wl.push(j);
        wl.next_sweep = now;
        std::thread::scope(|s| {
            let sh = Arc::clone(&shared);
            let h = s.spawn(move || {
                let reply = rx.recv().unwrap();
                assert_eq!(reply.rc, ffi::DS41_ERR_ADMISSION);
                assert_eq!(sh.requests.load(Ordering::Acquire), 0);
                assert_eq!(sh.bytes.load(Ordering::Acquire), 0);
                assert_eq!(sh.expired.load(Ordering::Acquire), 1);
            });
            wl.sweep();
            h.join().unwrap();
        });
    }
}
