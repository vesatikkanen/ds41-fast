//! Optional server totals, independent of diagnostics and Prometheus.
use std::io::{self, Write};
use std::sync::{Arc, Weak};
use std::time::Duration;

pub fn enabled(value: Option<&str>) -> bool {
    value == Some("1")
}

fn emit(out: &mut impl Write, prompt: u64, emitted: u64, reused: u64) -> io::Result<()> {
    // Format first so a short usage record can be a single pipe write even
    // when the normal diagnostic stream is also active.
    let line = format!("{{\"prompt_tokens_total\":{prompt},\"emitted_tokens_total\":{emitted},\"prefix_reused_tokens_total\":{reused}}}\n");
    out.write_all(line.as_bytes())
}

pub fn start(driver: &Arc<super::EngineDriver>) -> io::Result<()> {
    let driver = Arc::downgrade(driver);
    std::thread::Builder::new()
        .name("usage-counters".into())
        .spawn(move || loop {
            std::thread::sleep(Duration::from_secs(60));
            let Some(d) = Weak::upgrade(&driver) else {
                break;
            };
            let prompt = d.frontend_metrics.snapshot().prompt_tokens_total;
            let emitted = d.metrics().emitted_tokens_total;
            let reused = d
                .cached_prefix_stats
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map_or(0, |p| p.reused_tokens_total);
            drop(d);
            // Release the driver and all metric locks before touching the output.
            let _ = emit(&mut io::stderr(), prompt, emitted, reused);
        })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opt_in_only() {
        for value in [None, Some(""), Some("0"), Some("true"), Some("10")] {
            assert!(!enabled(value));
        }
        assert!(enabled(Some("1")));
    }

    #[test]
    fn one_line_of_server_totals() {
        let mut out = Vec::new();
        emit(&mut out, 12, 3, 4).unwrap();
        assert_eq!(out, b"{\"prompt_tokens_total\":12,\"emitted_tokens_total\":3,\"prefix_reused_tokens_total\":4}\n");
        assert!(emit(&mut &mut [0u8; 1][..], 1, 2, 3).is_err());
    }
}
