//! Worker restart backoff (`_on_worker_exit`): 1 s, 2 s, 4 s ... capped at
//! 30 s; a worker that ran for a minute, or reported `ready`, starts over.

use std::time::Duration;

pub const BASE_S: f64 = 1.0;
pub const MAX_S: f64 = 30.0;
pub const STABLE_RESET_S: f64 = 60.0;

#[derive(Debug, Default)]
pub struct Backoff {
    attempts: u32,
}

impl Backoff {
    /// The worker became ready.
    pub fn reset(&mut self) {
        self.attempts = 0;
    }

    /// Delay before the next respawn, after a worker that lived `uptime`.
    pub fn next_delay(&mut self, uptime: Duration) -> Duration {
        if uptime.as_secs_f64() > STABLE_RESET_S {
            self.attempts = 0;
        }
        // Past 2^5 the cap applies anyway; avoids shift overflow.
        let delay = (BASE_S * f64::from(1u32 << self.attempts.min(10))).min(MAX_S);
        self.attempts += 1;
        Duration::from_secs_f64(delay)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doubles_then_caps_at_30s() {
        let mut b = Backoff::default();
        let secs: Vec<u64> = (0..8)
            .map(|_| b.next_delay(Duration::ZERO).as_secs())
            .collect();
        assert_eq!(secs, [1, 2, 4, 8, 16, 30, 30, 30]);
    }

    #[test]
    fn stable_run_or_ready_resets() {
        let mut b = Backoff::default();
        b.next_delay(Duration::ZERO);
        b.next_delay(Duration::ZERO);
        assert_eq!(b.next_delay(Duration::from_secs(61)).as_secs(), 1);
        b.next_delay(Duration::ZERO);
        b.reset();
        assert_eq!(b.next_delay(Duration::from_secs(60)).as_secs(), 1);
    }
}
