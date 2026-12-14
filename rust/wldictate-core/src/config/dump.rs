//! `json.dump(config.to_dict(), f, indent=2)`: Python's pretty JSON for a
//! config value (`ensure_ascii`, `allow_nan`, insertion order).

use super::raw::Raw;
use crate::pycompat::py_float_repr;
use crate::pyjson::dumps_str;

const INDENT: usize = 2;

/// `json.dumps(value, indent=2)`. `Raw::Other` never occurs in a clean
/// config; it is written as `null`.
pub fn dumps_indent(value: &Raw) -> String {
    let mut out = String::new();
    write(&mut out, value, 0);
    out
}

fn float(f: f64) -> String {
    if f.is_nan() {
        "NaN".into()
    } else if f.is_infinite() {
        if f > 0.0 { "Infinity" } else { "-Infinity" }.into()
    } else {
        py_float_repr(f)
    }
}

fn newline(out: &mut String, depth: usize) {
    out.push('\n');
    out.extend(std::iter::repeat_n(' ', depth * INDENT));
}

fn write(out: &mut String, value: &Raw, depth: usize) {
    match value {
        Raw::None | Raw::Other => out.push_str("null"),
        Raw::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Raw::Int(i) => out.push_str(&i.to_string()),
        Raw::BigInt(s) => out.push_str(s),
        Raw::Float(f) => out.push_str(&float(*f)),
        Raw::Str(s) => out.push_str(&dumps_str(s)),
        Raw::List(items) if items.is_empty() => out.push_str("[]"),
        Raw::Map(items) if items.is_empty() => out.push_str("{}"),
        Raw::List(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                newline(out, depth + 1);
                write(out, item, depth + 1);
            }
            newline(out, depth);
            out.push(']');
        }
        Raw::Map(items) => {
            out.push('{');
            for (i, (key, item)) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                newline(out, depth + 1);
                out.push_str(&dumps_str(&key.text));
                out.push_str(": ");
                write(out, item, depth + 1);
            }
            newline(out, depth);
            out.push('}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::raw::map;
    use super::*;

    #[test]
    fn pretty_like_python() {
        let v = Raw::Map(map(vec![
            ("a", Raw::List(vec![Raw::Int(1), Raw::Float(1e16)])),
            ("b", Raw::Map(vec![])),
            ("é", Raw::Float(f64::NAN)),
        ]));
        assert_eq!(
            dumps_indent(&v),
            "{\n  \"a\": [\n    1,\n    1e+16\n  ],\n  \"b\": {},\n  \"\\u00e9\": NaN\n}"
        );
    }
}
