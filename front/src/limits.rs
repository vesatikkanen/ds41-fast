//! Two limits of the server: the memory for the pixels of new images (`DS41_VISION_HOST_MIB`) and the size of an HTTP request
//! (`DS41_HTTP_BODY_MIB`). Above 256 and 32 MiB each request also needs free RAM.

use crate::vision::{VisionHostGuard, VisionHostReservation};
use std::cell::RefCell;
use std::io::Write;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

const MIB: usize = 1 << 20;
pub const DEFAULT_HOST_PATCH_BYTES: usize = 256 * MIB;
/// An agent sends all its screenshots again in every turn: 60 of 1.5 MB are 115 MiB.
const DEFAULT_BODY_BYTES: usize = 128 * MIB;
/// A request up to this size is read without a look at the free RAM. For a larger one there is one place.
pub const SMALL_BODY_BYTES: usize = 32 * MIB;
/// In a large request, with the JSON inside the arguments of its tool calls. An empty list or object takes 3 bytes there and up
/// to about 250 in memory.
pub const MAX_VALUES: usize = 500_000;

/// Larger requests have not run on three Sparks. On one Spark the experts leave too little RAM for them.
fn default_body_bytes(world_size: u32) -> usize {
    if matches!(world_size, 1 | 3) { SMALL_BODY_BYTES } else { DEFAULT_BODY_BYTES }
}

static HOST_PATCH_BYTES: AtomicUsize = AtomicUsize::new(DEFAULT_HOST_PATCH_BYTES);
/// The rows of 256 MiB. The engine takes more if the RAM allows it.
const MIN_NEW_VISION_TOKENS: u32 = 26_214;
static NEW_VISION_TOKENS: AtomicU32 = AtomicU32::new(MIN_NEW_VISION_TOKENS);
static BODY_BYTES: AtomicUsize = AtomicUsize::new(DEFAULT_BODY_BYTES);
static LARGE_REQUESTS: AtomicUsize = AtomicUsize::new(0);
static REFUSED_CLIENTS: AtomicUsize = AtomicUsize::new(0);
/// So many refused clients at once are read to their end. They keep their connections, and `/health` needs one, too.
const MAX_REFUSED_CLIENTS: usize = 8;

thread_local! {
    /// Each HTTP thread reads one request.
    static LARGE_REQUEST: RefCell<Option<LargeRequest>> = const { RefCell::new(None) };
}

struct LargeRequest {
    _place: VisionHostReservation,
    /// So many values may still come, and one more. 0: there were too many.
    left: usize,
}

/// Why a large request has no place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoPlace {
    /// Another one is being read.
    Busy,
    /// So much is free, and that is too little for the request as it comes and for the values read from it.
    Ram(u64),
}

pub fn host_patch_bytes() -> usize {
    HOST_PATCH_BYTES.load(Ordering::Relaxed)
}

/// So many tokens of images can one request bring behind the prefix that the server reuses.
pub fn new_vision_tokens() -> u32 {
    NEW_VISION_TOKENS.load(Ordering::Relaxed)
}

/// `units`: `Ds41EngineInfo::vision_row_limit_units`. A token has 10 KiB. 0 is an older library.
pub fn set_row_limit(units: u8) {
    NEW_VISION_TOKENS.store((u32::from(units) * (64 << 20) / 10_240).max(MIN_NEW_VISION_TOKENS), Ordering::Relaxed);
}

pub fn body_bytes() -> usize {
    BODY_BYTES.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub host_patch_bytes: usize,
    pub body_bytes: usize,
}

impl Limits {
    pub fn from_env(world_size: u32) -> Result<Self, String> {
        Self::parse(world_size, |name| std::env::var_os(name).map(|v| v.to_string_lossy().into_owned()))
    }

    fn parse(world_size: u32, get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let mib = |name: &str, default: usize, min: usize, max: usize| match get(name) {
            Some(v) if !v.trim().is_empty() => match v.trim().parse::<usize>() {
                Ok(n) if (min..=max).contains(&n) => Ok(n * MIB),
                _ => Err(format!("{name}={v}: expected a whole number of MiB from {min} to {max}")),
            },
            _ => Ok(default),
        };
        Ok(Self {
            host_patch_bytes: mib("DS41_VISION_HOST_MIB", DEFAULT_HOST_PATCH_BYTES, 256, 1024)?,
            body_bytes: mib("DS41_HTTP_BODY_MIB", default_body_bytes(world_size), 1, 256)?,
        })
    }

    /// `free` is the RAM above the floor of the server once the model is loaded. More pixels than the default must fit there as a
    /// whole, as for each request (`vision::kept_file_limit`). If not, or if nobody knows, the default stays, and the text says why.
    /// A large request is only checked when it comes.
    fn that_fit(self, free: Option<u64>) -> (Self, Option<String>) {
        let want = self.host_patch_bytes;
        if want <= DEFAULT_HOST_PATCH_BYTES || free.is_some_and(|free| want as u64 <= free) {
            return (self, None);
        }
        let free = free.map_or("the free RAM is unknown".to_string(), |f| format!("only {} MiB are free above DS41_MIN_FREE_MIB and the work memory of two picture decoders", f >> 20));
        (
            Self { host_patch_bytes: DEFAULT_HOST_PATCH_BYTES, ..self },
            Some(format!("DS41_VISION_HOST_MIB={0} needs {0} MiB, but {free}: the default stays", want / MIB)),
        )
    }

    /// Call it once the model is loaded.
    pub fn install(self) {
        let (fit, why) = self.that_fit(free_ram());
        if let Some(why) = why {
            eprintln!("ds41-serve: {why}");
        }
        fit.set();
        eprintln!("ds41-serve limits: vision_host_mib={} http_body_mib={} new_vision_tokens={}", fit.host_patch_bytes / MIB, fit.body_bytes / MIB, new_vision_tokens());
    }

    pub fn set(self) {
        HOST_PATCH_BYTES.store(self.host_patch_bytes, Ordering::Relaxed);
        BODY_BYTES.store(self.body_bytes, Ordering::Relaxed);
    }
}

/// The RAM above the floor of the server and above what the decoders of pictures may need.
fn free_ram() -> Option<u64> {
    if cfg!(test) {
        return Some(1 << 30);
    }
    crate::vision_cache::mem_available().map(|a| a.saturating_sub(crate::vision_cache::min_free_bytes() + crate::vision::DECODING_BYTES as u64))
}

/// The parser counts down from here and gives back what is left (`set_values_left`). At 0 it stops.
pub fn values_left() -> usize {
    LARGE_REQUEST.with(|r| r.borrow().as_ref().map_or(usize::MAX, |l| l.left))
}

pub fn set_values_left(left: usize) {
    LARGE_REQUEST.with(|r| if let Some(l) = r.borrow_mut().as_mut() { l.left = left });
}

/// For JSON that an earlier request brought: it does not count for this one.
pub fn uncounted<T>(read: impl FnOnce() -> T) -> T {
    let left = values_left();
    set_values_left(usize::MAX);
    let read = read();
    set_values_left(left);
    read
}

/// For JSON inside a text, where an error of the parser otherwise means that it is only a text.
pub fn check_values() -> Result<(), String> {
    if values_left() == 0 { Err(too_many_values()) } else { Ok(()) }
}

pub fn too_many_values() -> String {
    format!("more than {MAX_VALUES} values in a request above {} MiB", SMALL_BODY_BYTES / MIB)
}

/// The room of a large request is for pictures. Text takes many times its size when it becomes tokens. In a smaller request
/// there is nothing to check.
pub fn check_text(bytes: usize) -> Result<(), String> {
    if bytes > SMALL_BODY_BYTES && LARGE_REQUEST.with(|r| r.borrow().is_some()) {
        return Err(format!("more than {} MiB of text", SMALL_BODY_BYTES / MIB));
    }
    Ok(())
}

/// The same for a prompt, with 1 MiB more for what it adds to the text.
pub fn check_prompt(bytes: usize) -> Result<(), String> {
    check_text(bytes.saturating_sub(MIB))
}

/// The place for a request above `SMALL_BODY_BYTES`. There is one, and this thread keeps it until `release_large` or its end.
pub fn reserve_large(bytes: usize) -> Result<(), NoPlace> {
    let place = VisionHostGuard::try_reserve_in(&LARGE_REQUESTS, 1, 1).map_err(|_| NoPlace::Busy)?;
    let free = free_ram().unwrap_or(0);
    if 2 * bytes as u64 > free {
        return Err(NoPlace::Ram(free));
    }
    LARGE_REQUEST.with(|r| *r.borrow_mut() = Some(LargeRequest { _place: place, left: MAX_VALUES + 1 }));
    Ok(())
}

/// The prompt is ready, with the arguments of all tool calls, or the request ended before.
pub fn release_large() {
    LARGE_REQUEST.with(|r| r.borrow_mut().take());
}

/// Gives the place back with the first byte of an answer, whatever it is: a client can read slowly.
pub struct Answer<'a, W>(pub &'a mut W);

impl<W: Write> Write for Answer<'_, W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        release_large();
        self.0.write(bytes)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}

/// The right to wait for a refused client that still sends. None: there are too many already.
pub fn refused_client() -> Option<VisionHostReservation> {
    VisionHostGuard::try_reserve_in(&REFUSED_CLIENTS, 1, MAX_REFUSED_CLIENTS).ok()
}

/// For tests that take the place: they run at the same time.
#[cfg(test)]
pub static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(patches: &str, body: &str) -> Result<Limits, String> {
        Limits::parse(4, |name| Some(if name == "DS41_VISION_HOST_MIB" { patches } else { body }.to_string()))
    }

    #[test]
    fn tokens_of_the_row_limit() {
        // 32 units of 64 MiB: 216 full HD images. More would not fit in 32 bits of bytes.
        assert_eq!([0u8, 4, 8, 32].map(|u| (u32::from(u) * (64 << 20) / 10_240).max(MIN_NEW_VISION_TOKENS)), [26_214, 26_214, 52_428, 209_715]);
    }

    #[test]
    fn limits_have_a_range_and_need_free_ram() {
        let default = Limits { host_patch_bytes: 256 * MIB, body_bytes: 128 * MIB };
        for world_size in 1..=4 {
            let body_bytes = if world_size == 2 || world_size == 4 { 128 * MIB } else { 32 * MIB };
            assert_eq!(Limits::parse(world_size, |_| None), Ok(Limits { body_bytes, ..default }));
            assert_eq!(Limits::parse(world_size, |_| Some("256".to_string())).unwrap().body_bytes, 256 * MIB);
        }
        assert_eq!(parse("", " "), Ok(default));
        let raised = parse("512", "64").unwrap();
        assert_eq!(raised, Limits { host_patch_bytes: 512 * MIB, body_bytes: 64 * MIB });
        for (patches, body, name) in [("255", "32", "VISION_HOST"), ("1025", "32", "VISION_HOST"), ("256", "0", "HTTP_BODY"),
                                      ("256", "257", "HTTP_BODY"), ("1g", "32", "VISION_HOST"), ("-1", "32", "VISION_HOST")] {
            let err = parse(patches, body).unwrap_err();
            assert!(err.contains(name) && err.contains("MiB from"), "{err}");
        }
        // The size of a request stays as it is: its RAM is only needed when it comes.
        let fallback = Limits { body_bytes: 64 * MIB, ..default };
        assert_eq!(raised.that_fit(None).0, fallback);
        assert!(raised.that_fit(None).1.unwrap().contains("the free RAM is unknown"));
        assert_eq!(default.that_fit(None), (default, None));
        assert_eq!(raised.that_fit(Some(512 << 20)), (raised, None));
        let (fit, why) = raised.that_fit(Some(511 << 20));
        assert_eq!(fit, fallback);
        assert!(why.unwrap().contains("DS41_VISION_HOST_MIB=512 needs 512 MiB, but only 511 MiB are free"));
        // What the start accepts, an idle server also gives to one request. Otherwise that request gets a 503 for ever.
        let floor = 4_000u64 << 20;
        for free in (0..1200u64).step_by(16).map(|mib| mib << 20) {
            for want in [256, 257, 512, 1024] {
                let kept = Limits { host_patch_bytes: want * MIB, ..default }.that_fit(Some(free)).0.host_patch_bytes;
                assert_eq!(crate::vision::kept_file_limit(0, Some(floor + free), floor, kept), kept, "free {free}, want {want}");
            }
        }
    }
}
