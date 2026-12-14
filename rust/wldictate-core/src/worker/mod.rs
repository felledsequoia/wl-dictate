//! The dictation worker (`wldictate/worker.py`), ported in parts.
//!
//! [`route`]: what a finalized utterance does (voice command, verbatim
//! escape, stop phrase, contextual transform). [`session_join_timeout`]:
//! how long a stopping session may take.

pub mod capture;
pub mod engine;
pub mod route;
pub mod run;
pub mod session;

use crate::streaming::FINAL_DECODE_TIMEOUT_S;

/// Whole-recording decode budget of the parakeet-batch engine.
pub const BATCH_DECODE_BUDGET_S: f64 = 60.0;
/// Margin for typing the final sync/replacement and teardown.
const JOIN_MARGIN_S: f64 = 10.0;

/// Upper bound on legitimate session-thread shutdown work.
///
/// Derived from the same budgets the thread itself honors, so a healthy
/// thread is never declared wedged (the old fixed 10 s join was *shorter*
/// than the shutdown path's own timeouts, producing spurious "did not stop
/// in time" errors and orphaned threads holding the mic and emitter):
///
/// - finalize(): worst case waits a timed-out speculative final decode
///   plus a fresh one; 2 × FINAL_DECODE_TIMEOUT_S;
/// - coordinator.drain(): the in-flight transform's full LLM budget,
///   `contextual.timeout_s` (config-validated ≤ 60);
/// - margin for typing the final sync/replacement and teardown.
///
/// The parakeet-batch engine decodes the whole recording after stop, so it
/// also gets the batch decode budget.
pub fn session_join_timeout(contextual_timeout_s: f64, batch_engine: bool) -> f64 {
    let base = 2.0 * FINAL_DECODE_TIMEOUT_S + contextual_timeout_s + JOIN_MARGIN_S;
    base + if batch_engine {
        BATCH_DECODE_BUDGET_S
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_timeout_covers_budgets() {
        assert_eq!(session_join_timeout(60.0, false), 90.0);
        assert_eq!(session_join_timeout(60.0, true), 150.0);
    }
}
