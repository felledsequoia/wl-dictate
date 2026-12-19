//! Durations typed by people: "Never", "45" (minutes), "45 min", "2 h",
//! "90 s". The config keeps seconds; the window shows the friendliest
//! unit that is exact. [IV][CMV]

use wldictate_core::pycompat::strip;

const MINUTE: f64 = 60.0;
const HOUR: f64 = 3600.0;
/// What 0 s means in this field.
pub const NEVER: &str = "Never";

/// Typed text -> seconds; `None` when it does not parse. A bare number is
/// minutes.
pub fn parse(text: &str) -> Option<f64> {
    let t = strip(text).to_ascii_lowercase();
    if t == NEVER.to_ascii_lowercase() || t == "off" {
        return Some(0.0);
    }
    let split = t
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(t.len());
    let (num, unit) = t.split_at(split);
    let n: f64 = num
        .parse()
        .ok()
        .filter(|v: &f64| v.is_finite() && *v >= 0.0)?;
    let scale = match strip(unit) {
        "" | "m" | "min" | "mins" | "minute" | "minutes" => MINUTE,
        "h" | "hr" | "hrs" | "hour" | "hours" => HOUR,
        "s" | "sec" | "secs" | "second" | "seconds" => 1.0,
        _ => return None,
    };
    Some(n * scale)
}

/// Seconds -> text: "Never", "2 hours", "45 min" or "90 s".
pub fn format(secs: f64) -> String {
    let s = secs.round() as i64;
    if s <= 0 {
        return NEVER.to_owned();
    }
    let (h, m) = (HOUR as i64, MINUTE as i64);
    match s {
        _ if s % h == 0 && s / h == 1 => "1 hour".to_owned(),
        _ if s % h == 0 => format!("{} hours", s / h),
        _ if s % m == 0 => format!("{} min", s / m),
        _ => format!("{s} s"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_what_people_type() {
        for (t, want) in [
            ("Never", 0.0),
            ("off", 0.0),
            ("45", 2700.0),
            ("45 min", 2700.0),
            ("1.5h", 5400.0),
            ("2 hours", 7200.0),
            ("90 s", 90.0),
            (" 10 Minutes ", 600.0),
        ] {
            assert_eq!(parse(t), Some(want), "{t}");
        }
        for t in ["", "abc", "-5", "5 days", "min"] {
            assert_eq!(parse(t), None, "{t}");
        }
    }

    #[test]
    fn formats_in_the_exact_unit() {
        assert_eq!(format(0.0), "Never");
        assert_eq!(format(3600.0), "1 hour");
        assert_eq!(format(7200.0), "2 hours");
        assert_eq!(format(5400.0), "90 min");
        assert_eq!(format(2700.0), "45 min");
        assert_eq!(format(90.0), "90 s");
        for t in ["45 min", "2 hours", "90 s", "Never"] {
            assert_eq!(format(parse(t).unwrap()), t);
        }
    }
}
