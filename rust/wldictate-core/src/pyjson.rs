//! A JSON reader and writer with Python `json` semantics, for the
//! tray/worker protocol (`json.loads` / `json.dumps` defaults).
//!
//! Reading accepts what `json.loads` accepts: `NaN`, `Infinity`,
//! `-Infinity`, arbitrary-size integers (kept as text), duplicate keys
//! (last wins). Lone surrogate escapes become U+FFFD (Rust strings cannot
//! hold them). Nesting deeper than [`MAX_DEPTH`] is rejected.

/// Python raises RecursionError near its recursion limit (1000).
pub const MAX_DEPTH: usize = 900;
/// `sys.get_int_max_str_digits()` default: longer integer literals make
/// `json.loads` raise ValueError.
pub const MAX_INT_DIGITS: usize = 4300;

/// Why `loads` failed: Python raises ValueError or RecursionError.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadError {
    Invalid,
    TooDeep,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    /// An integer literal, as written (any size).
    Int(String),
    Float(f64),
    Str(String),
    List(Vec<Json>),
    /// Keys in first-seen order; a duplicate key replaces the value.
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(kv) => kv.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
}

struct Reader<'a> {
    b: &'a [u8],
    s: &'a str,
    i: usize,
    depth: usize,
    too_deep: bool,
}

fn is_ws(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r')
}

/// `json.loads(text)`.
pub fn loads(text: &str) -> Result<Json, LoadError> {
    let mut r = Reader {
        b: text.as_bytes(),
        s: text,
        i: 0,
        depth: 0,
        too_deep: false,
    };
    r.ws();
    let v = r.value();
    if r.too_deep {
        return Err(LoadError::TooDeep);
    }
    r.ws();
    v.filter(|_| r.i == r.b.len()).ok_or(LoadError::Invalid)
}

impl Reader<'_> {
    fn ws(&mut self) {
        while self.i < self.b.len() && is_ws(self.b[self.i]) {
            self.i += 1;
        }
    }

    fn eat(&mut self, lit: &str) -> bool {
        let ok = self.s[self.i..].starts_with(lit);
        if ok {
            self.i += lit.len();
        }
        ok
    }

    fn value(&mut self) -> Option<Json> {
        match *self.b.get(self.i)? {
            b'{' => self.nested(Self::object),
            b'[' => self.nested(Self::list),
            b'"' => self.string().map(Json::Str),
            b'n' if self.eat("null") => Some(Json::Null),
            b't' if self.eat("true") => Some(Json::Bool(true)),
            b'f' if self.eat("false") => Some(Json::Bool(false)),
            b'N' if self.eat("NaN") => Some(Json::Float(f64::NAN)),
            b'I' if self.eat("Infinity") => Some(Json::Float(f64::INFINITY)),
            b'-' if self.eat("-Infinity") => Some(Json::Float(f64::NEG_INFINITY)),
            _ => self.number(),
        }
    }

    fn nested(&mut self, f: fn(&mut Self) -> Option<Json>) -> Option<Json> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            self.too_deep = true;
            return None;
        }
        let v = f(self);
        self.depth -= 1;
        v
    }

    fn digits(&mut self) -> usize {
        let start = self.i;
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        self.i - start
    }

    /// `-?(0|[1-9]\d*)(\.\d+)?([eE][-+]?\d+)?`; the fraction and exponent
    /// parts are optional (a bare "1." stops before the dot).
    fn number(&mut self) -> Option<Json> {
        let start = self.i;
        self.eat("-");
        match self.b.get(self.i) {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                self.digits();
            }
            _ => return None,
        }
        let int_end = self.i;
        self.fraction();
        self.exponent();
        let text = &self.s[start..self.i];
        if self.i == int_end {
            let digits = text.len() - usize::from(text.starts_with('-'));
            return (digits <= MAX_INT_DIGITS).then(|| Json::Int(text.to_owned()));
        }
        text.parse().ok().map(Json::Float)
    }

    fn fraction(&mut self) {
        let save = self.i;
        if self.eat(".") && self.digits() == 0 {
            self.i = save;
        }
    }

    fn exponent(&mut self) {
        let save = self.i;
        if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if self.digits() == 0 {
                self.i = save;
            }
        }
    }

    fn hex4(&mut self) -> Option<u32> {
        let h = self.s.get(self.i..self.i + 4)?;
        if !h.bytes().all(|c| c.is_ascii_hexdigit()) {
            return None;
        }
        self.i += 4;
        u32::from_str_radix(h, 16).ok()
    }

    /// `\uXXXX`, joining a surrogate pair when one follows.
    fn unicode(&mut self) -> Option<char> {
        let hi = self.hex4()?;
        if (0xd800..0xdc00).contains(&hi) && self.s[self.i..].starts_with("\\u") {
            let save = self.i;
            self.i += 2;
            match self.hex4() {
                Some(lo) if (0xdc00..0xe000).contains(&lo) => {
                    return char::from_u32(0x10000 + ((hi - 0xd800) << 10) + (lo - 0xdc00));
                }
                Some(_) => self.i = save,
                None => return None,
            }
        }
        Some(char::from_u32(hi).unwrap_or('\u{fffd}'))
    }

    fn escape(&mut self) -> Option<char> {
        let c = *self.b.get(self.i)?;
        self.i += 1;
        Some(match c {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{8}',
            b'f' => '\u{c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => return self.unicode(),
            _ => return None,
        })
    }

    fn string(&mut self) -> Option<String> {
        self.i += 1; // opening quote
        let mut out = String::new();
        loop {
            let c = self.s[self.i..].chars().next()?;
            self.i += c.len_utf8();
            match c {
                '"' => return Some(out),
                '\\' => out.push(self.escape()?),
                c if (c as u32) < 0x20 => return None, // strict: no control chars
                c => out.push(c),
            }
        }
    }

    fn list(&mut self) -> Option<Json> {
        self.i += 1;
        let mut out = vec![];
        self.ws();
        if self.eat("]") {
            return Some(Json::List(out));
        }
        loop {
            self.ws();
            out.push(self.value()?);
            self.ws();
            if self.eat("]") {
                return Some(Json::List(out));
            }
            if !self.eat(",") {
                return None;
            }
        }
    }

    fn object(&mut self) -> Option<Json> {
        self.i += 1;
        let mut out: Vec<(String, Json)> = vec![];
        self.ws();
        if self.eat("}") {
            return Some(Json::Obj(out));
        }
        loop {
            self.ws();
            if self.b.get(self.i) != Some(&b'"') {
                return None;
            }
            let k = self.string()?;
            self.ws();
            if !self.eat(":") {
                return None;
            }
            self.ws();
            let v = self.value()?;
            match out.iter_mut().find(|(o, _)| *o == k) {
                Some(slot) => slot.1 = v,
                None => out.push((k, v)),
            }
            self.ws();
            if self.eat("}") {
                return Some(Json::Obj(out));
            }
            if !self.eat(",") {
                return None;
            }
        }
    }
}

/// `json.dumps(s)` for a string (`ensure_ascii=True`).
pub fn dumps_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            c => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            }
        }
    }
    out.push('"');
    out
}

/// `json.dumps({...})` for (key, already-dumped value) pairs.
pub fn dumps_obj(fields: &[(&str, String)]) -> String {
    let body: Vec<String> = fields
        .iter()
        .map(|(k, v)| format!("{}: {v}", dumps_str(k)))
        .collect();
    format!("{{{}}}", body.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_like_python() {
        assert_eq!(
            loads(" {\"a\": [1, 2.5e1, NaN]} ")
                .unwrap()
                .get("a")
                .map(|v| matches!(v, Json::List(l) if l.len() == 3)),
            Some(true)
        );
        assert_eq!(
            loads("123456789012345678901234567890"),
            Ok(Json::Int("123456789012345678901234567890".into()))
        );
        assert_eq!(
            loads("{\"a\": 1, \"a\": 2}"),
            Ok(Json::Obj(vec![("a".into(), Json::Int("2".into()))]))
        );
        assert_eq!(
            loads("\"\\ud83d\\ude00\\u00e9\""),
            Ok(Json::Str("😀é".into()))
        );
        for bad in [
            "1.",
            "01",
            "{\"a\" 1}",
            "[1,]",
            "\"\t\"",
            "\"\\x\"",
            "{} x",
            "-",
            "nul",
        ] {
            assert_eq!(loads(bad), Err(LoadError::Invalid), "{bad}");
        }
        assert_eq!(loads(&"[".repeat(5000)), Err(LoadError::TooDeep));
        assert_eq!(loads(&"9".repeat(4301)), Err(LoadError::Invalid));
        {}
    }

    #[test]
    fn writes_like_python() {
        assert_eq!(
            dumps_str("a\"\\\né😀\u{1}"),
            "\"a\\\"\\\\\\n\\u00e9\\ud83d\\ude00\\u0001\""
        );
        assert_eq!(
            dumps_obj(&[("cmd", dumps_str("x")), ("device", "3".into())]),
            "{\"cmd\": \"x\", \"device\": 3}"
        );
    }
}
