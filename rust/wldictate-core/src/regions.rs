//! Correcting-mode screen regions: the minimal common-prefix diff that
//! syncs already-typed tentative text to a desired string. Port of
//! `CorrectingEmitter`'s state (`wldictate/emitter.py`); the device call
//! between [`Regions::plan`] and [`Regions::commit`] stays with the caller.
//!
//! Lengths and indices count Unicode scalar values, as Python `str` does.

/// Safety cap on backspaces per sync: a pathological diff rewrites at most
/// the last N physical characters instead of machine-gunning the whole
/// utterance.
pub const MAX_BACKSPACES: i64 = 500;

/// One device rewrite: delete `backspaces` characters, type `suffix`; on
/// success the screen becomes its first `keep` characters plus the typed text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub keep: usize,
    pub backspaces: i64,
    pub suffix: String,
}

/// What `sync` must do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Sync {
    /// Device failure earlier: screen state unknown, refuse.
    Frozen,
    /// Screen already shows the desired text.
    Noop,
    Rewrite(Plan),
}

fn chars_len(s: &str) -> usize {
    s.chars().count()
}

/// The first `n` characters of `s` (all of it when shorter).
fn head(s: &str, n: usize) -> &str {
    s.char_indices().nth(n).map_or(s, |(i, _)| &s[..i])
}

/// `s` from character `n` on ("" when shorter).
fn tail(s: &str, n: usize) -> &str {
    s.char_indices().nth(n).map_or("", |(i, _)| &s[i..])
}

/// Text typed this utterance, the previous utterance's region (one level of
/// history: revise-in-place and "scratch that" reach back across the
/// baseline), and whether a device failure left the screen unknown.
#[derive(Debug, Clone, Default)]
pub struct Regions {
    screen: String,
    prev: String,
    frozen: bool,
}

impl Regions {
    /// Advance the typing baseline; the previous utterance's region is kept
    /// (revisable/deletable), anything older is immutable. `carry`: this
    /// utterance seamlessly continues the previous one (long-speech
    /// rollover); the previous region accumulates instead of being replaced.
    pub fn begin_utterance(&mut self, carry: bool) {
        let screen = std::mem::take(&mut self.screen);
        if self.frozen {
            self.prev.clear();
        } else if carry {
            self.prev.push_str(&screen);
        } else {
            self.prev = screen;
        }
        self.frozen = false;
    }

    /// Physical length of the previous utterance's region (0 = none).
    pub fn previous_len(&self) -> usize {
        chars_len(&self.prev)
    }

    /// Fold the previous region into the current mutable one, so the next
    /// sync can rewrite or delete across both. False: nothing to reach.
    pub fn merge_previous(&mut self) -> bool {
        if self.frozen || self.prev.is_empty() {
            return false;
        }
        self.screen = std::mem::take(&mut self.prev) + &self.screen;
        true
    }

    /// Text of the current mutable region.
    pub fn logical(&self) -> &str {
        &self.screen
    }

    /// Text of the previous utterance's region.
    pub fn previous_logical(&self) -> &str {
        &self.prev
    }

    pub fn frozen(&self) -> bool {
        self.frozen
    }

    /// Screen ownership ended (e.g. Return sent a chat message).
    pub fn reset_regions(&mut self) {
        self.screen.clear();
        self.prev.clear();
    }

    /// The rewrite that makes the screen show `desired`, never deleting
    /// more than `cap` characters.
    pub fn plan(&self, desired: &str, cap: i64) -> Sync {
        if self.frozen {
            return Sync::Frozen;
        }
        let len = chars_len(&self.screen) as i64;
        let p = self
            .screen
            .chars()
            .zip(desired.chars())
            .take_while(|(a, b)| a == b)
            .count() as i64;
        let (mut p, mut backspaces) = (p, len - p);
        if backspaces > cap {
            // Pathological rewrite: keep the (possibly wrong) older prefix
            // and rewrite only the last `cap` chars.
            p = len - cap;
            backspaces = cap;
        }
        let suffix = tail(desired, p as usize);
        if backspaces == 0 && suffix.is_empty() {
            return Sync::Noop;
        }
        Sync::Rewrite(Plan {
            keep: p as usize,
            backspaces,
            suffix: suffix.to_string(),
        })
    }

    /// The device typed `typed` for `plan`.
    pub fn commit(&mut self, keep: usize, typed: &str) {
        self.screen = head(&self.screen, keep).to_string() + typed;
    }

    /// The device failed: some keys may have landed, state unknown.
    pub fn freeze(&mut self) {
        self.frozen = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sync(r: &mut Regions, desired: &str, cap: i64) -> Option<Plan> {
        match r.plan(desired, cap) {
            Sync::Rewrite(p) => {
                r.commit(p.keep, &p.suffix);
                Some(p)
            }
            _ => None,
        }
    }

    #[test]
    fn diff_and_cap() {
        let mut r = Regions::default();
        let p = sync(&mut r, "héllo wörld", 500).unwrap();
        assert_eq!(
            (p.keep, p.backspaces, p.suffix.as_str()),
            (0, 0, "héllo wörld")
        );
        let p = sync(&mut r, "héllo world", 500).unwrap();
        assert_eq!((p.keep, p.backspaces, p.suffix.as_str()), (7, 4, "orld"));
        assert_eq!(r.plan("héllo world", 500), Sync::Noop);
        let p = sync(&mut r, "x", 3).unwrap();
        assert_eq!((p.keep, p.backspaces, p.suffix.as_str()), (8, 3, ""));
        assert_eq!(r.logical(), "héllo wo");
    }

    #[test]
    fn regions_history() {
        let mut r = Regions::default();
        sync(&mut r, "one", 500);
        r.begin_utterance(false);
        sync(&mut r, "two", 500);
        r.begin_utterance(true);
        assert_eq!(r.previous_logical(), "onetwo");
        assert_eq!(r.previous_len(), 6);
        sync(&mut r, "3", 500);
        assert!(r.merge_previous());
        assert_eq!(r.logical(), "onetwo3");
        r.freeze();
        assert_eq!(r.plan("x", 500), Sync::Frozen);
        assert!(!r.merge_previous());
        r.begin_utterance(false);
        assert_eq!((r.previous_logical(), r.frozen()), ("", false));
    }
}
