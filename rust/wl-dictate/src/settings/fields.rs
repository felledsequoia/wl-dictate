//! One editable value of the form: the Rust twin of `settings_widgets.Editor`
//! (value in the config's plain types, text/number/choice state of the
//! widget).

use wldictate_core::config::raw::Raw;
use wldictate_core::pycompat::strip;
use wldictate_core::wordfix::{format_rules, parse_rules};

use super::duration;
use super::model::{format_map, map_pairs, parse_list, parse_map, str_map};
use super::schema::{Kind, Setting};

/// `(value, label)`; the value is `None` for "System default".
pub type Choice = (Option<String>, String);

#[derive(Debug, Clone, PartialEq)]
pub enum Val {
    Bool(bool),
    Num(f64),
    Text(String),
    /// Index into `choices`.
    Pick(usize),
}

#[derive(Debug, Clone)]
pub struct Field {
    pub s: &'static Setting,
    pub choices: Vec<Choice>,
    pub val: Val,
}

pub fn static_choices(s: &Setting) -> Vec<Choice> {
    s.choices
        .iter()
        .map(|(v, l)| (Some((*v).to_owned()), (*l).to_owned()))
        .collect()
}

fn truthy(raw: Option<&Raw>) -> bool {
    match raw {
        Some(Raw::Bool(b)) => *b,
        Some(Raw::Int(i)) => *i != 0,
        Some(Raw::Float(f)) => *f != 0.0,
        Some(Raw::Str(s)) => !s.is_empty(),
        Some(Raw::List(l)) => !l.is_empty(),
        Some(Raw::Map(m)) => !m.is_empty(),
        _ => false,
    }
}

impl Field {
    /// `choices`: the runtime options of the device/gpu/profile kinds.
    pub fn new(s: &'static Setting, choices: Option<Vec<Choice>>) -> Self {
        let val = match s.kind {
            Kind::Bool => Val::Bool(false),
            Kind::Int | Kind::Float | Kind::Duration => Val::Num(s.minimum),
            Kind::Choice | Kind::Device | Kind::Profile | Kind::Gpu => Val::Pick(0),
            _ => Val::Text(String::new()),
        };
        Self {
            s,
            choices: choices.unwrap_or_else(|| static_choices(s)),
            val,
        }
    }

    /// Qt's spin box: round (to the decimals, or to an integer), then clamp.
    fn fit(&self, v: f64) -> f64 {
        let v = if self.s.kind == Kind::Int {
            v.round_ties_even()
        } else {
            let scale = 10f64.powi(self.s.decimals as i32);
            (v * scale).round() / scale
        };
        v.clamp(self.s.minimum, self.s.maximum)
    }

    fn clamp(&self, v: f64) -> f64 {
        v.clamp(self.s.minimum, self.s.maximum)
    }

    /// Duration kind: typed text sets the value when it parses (kept
    /// otherwise, so half-typed text never wipes it).
    pub fn edit_duration(&mut self, text: &str) {
        if let Some(v) = duration::parse(text) {
            self.val = Val::Num(self.clamp(v));
        }
    }

    /// Duration kind: preset `i` picked.
    pub fn pick_duration(&mut self, i: usize) {
        let secs = self
            .choices
            .get(i)
            .and_then(|(v, _)| v.as_deref()?.parse().ok());
        if let Some(v) = secs {
            self.val = Val::Num(self.clamp(v));
        }
    }

    /// `set_value`: the widget takes the config value (clamped like Qt).
    pub fn set(&mut self, raw: Option<&Raw>) {
        self.val = match self.s.kind {
            Kind::Bool => Val::Bool(truthy(raw)),
            Kind::Int | Kind::Float => {
                Val::Num(self.fit(raw.and_then(Raw::as_number).unwrap_or(0.0)))
            }
            Kind::Duration => Val::Num(self.clamp(raw.and_then(Raw::as_number).unwrap_or(0.0))),
            Kind::Choice | Kind::Device | Kind::Profile | Kind::Gpu => Val::Pick(self.pick(raw)),
            Kind::Str | Kind::File | Kind::Combo | Kind::Text | Kind::Hotkey => {
                Val::Text(raw.map_or("", Raw::as_str).into())
            }
            Kind::List => Val::Text(match raw {
                Some(Raw::List(items)) => {
                    let lines: Vec<&str> = items.iter().map(Raw::as_str).collect();
                    lines.join("\n")
                }
                _ => String::new(),
            }),
            Kind::Map => Val::Text(format_map(&map_pairs(raw))),
            Kind::Fixes => Val::Text(format_rules(&map_pairs(raw))),
        };
    }

    /// Index of the choice for `raw`; an unknown saved value is appended so
    /// the choice stays visible.
    fn pick(&mut self, raw: Option<&Raw>) -> usize {
        let want = match raw {
            Some(Raw::Str(s)) => Some(s.clone()),
            _ => None,
        };
        if let Some(i) = self.choices.iter().position(|(v, _)| *v == want) {
            return i;
        }
        match want {
            Some(v) => {
                self.choices.push((Some(v.clone()), v));
                self.choices.len() - 1
            }
            None => 0,
        }
    }

    /// `value()`: the config value the widget holds.
    pub fn get(&self) -> Raw {
        match (&self.val, self.s.kind) {
            (Val::Bool(b), _) => Raw::Bool(*b),
            (Val::Num(n), Kind::Int) => Raw::Int(*n as i128),
            (Val::Num(n), _) => Raw::Float(*n),
            (Val::Pick(i), _) => match self.choices.get(*i) {
                Some((Some(v), _)) => Raw::Str(v.clone()),
                _ => Raw::None,
            },
            (Val::Text(t), kind) => self.text_value(t, kind),
        }
    }

    fn text_value(&self, t: &str, kind: Kind) -> Raw {
        match kind {
            Kind::Text => Raw::Str(t.to_owned()),
            Kind::List => Raw::List(parse_list(t).into_iter().map(Raw::Str).collect()),
            Kind::Map => str_map(parse_map(t)),
            Kind::Fixes => str_map(parse_rules(t)),
            Kind::Combo => {
                let t = strip(t);
                // A label typed or picked maps back to its value.
                let hit = self.choices.iter().find(|(_, l)| l == t);
                Raw::Str(hit.and_then(|(v, _)| v.clone()).unwrap_or_else(|| t.into()))
            }
            _ => Raw::Str(strip(t).to_owned()),
        }
    }

    pub fn text(&self) -> &str {
        match &self.val {
            Val::Text(t) => t,
            _ => "",
        }
    }

    pub fn num(&self) -> f64 {
        match self.val {
            Val::Num(n) => n,
            _ => 0.0,
        }
    }

    fn special_shown(&self) -> bool {
        !self.s.special_zero.is_empty() && self.s.minimum == 0.0 && self.num() == 0.0
    }

    /// What the number field shows ("Never" at the special value).
    pub fn number_text(&self) -> String {
        if self.special_shown() {
            return self.s.special_zero.to_owned();
        }
        match self.s.kind {
            Kind::Int => format!("{}", self.num() as i64),
            _ => format!("{:.*}", self.s.decimals as usize, self.num()),
        }
    }

    /// What a spin box shows: the number and its suffix, or the special
    /// word (`QDoubleSpinBox.text`).
    pub fn shown(&self) -> String {
        if self.special_shown() {
            return self.number_text();
        }
        format!("{}{}", self.number_text(), self.s.suffix)
    }

    /// Typed text -> a number (suffix and the special word accepted).
    fn parse_number(&self, text: &str) -> Option<f64> {
        let t = strip(text);
        if !self.s.special_zero.is_empty() && t == self.s.special_zero {
            return Some(0.0);
        }
        let t = strip(t.strip_suffix(strip(self.s.suffix)).unwrap_or(t));
        t.parse::<f64>().ok().filter(|v| v.is_finite())
    }

    /// Keystroke: keep the value when the text parses, never rewrite it.
    pub fn edit_number(&mut self, text: &str) {
        if let Some(v) = self.parse_number(text) {
            self.val = Val::Num(self.fit(v));
        }
    }

    /// Enter / focus lost: settle the value and return the text to show.
    pub fn commit_number(&mut self, text: &str) -> String {
        self.edit_number(text);
        self.shown()
    }

    pub fn step(&mut self, dir: i32) -> String {
        self.val = Val::Num(self.fit(self.num() + self.s.step * f64::from(dir)));
        self.shown()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::schema::pages;

    fn field(path: &str) -> Field {
        let s = pages()
            .flat_map(|p| p.groups)
            .flat_map(|g| g.settings)
            .find(|s| s.path == path)
            .unwrap();
        Field::new(s, None)
    }

    #[test]
    fn numbers_clamp_round_and_special() {
        let mut f = field("vad.speculative_silence_ms");
        f.set(Some(&Raw::Int(0)));
        assert_eq!(f.shown(), "Off");
        assert_eq!(f.step(1), "50 ms");
        assert_eq!(f.get(), Raw::Int(50));
        assert_eq!(f.commit_number("999999"), "2000 ms");
        assert_eq!(f.commit_number("Off"), "Off");
        let mut g = field("hands_free.wake_threshold");
        g.set(Some(&Raw::Float(0.15)));
        assert_eq!(g.step(-1), "0.14");
        g.edit_number("5");
        assert_eq!(g.get(), Raw::Float(0.99));
        g.edit_number("abc"); // unparsable: value kept
        assert_eq!(g.get(), Raw::Float(0.99));
    }

    #[test]
    fn duration_presets_and_typing() {
        let mut f = field("model_idle_unload_s");
        f.set(Some(&Raw::Float(0.0)));
        assert_eq!(duration::format(f.num()), "Never");
        f.pick_duration(4);
        assert_eq!(f.get(), Raw::Float(3600.0));
        f.edit_duration("45");
        assert_eq!(f.get(), Raw::Float(2700.0));
        f.edit_duration("4"); // mid-typing "45": still a value
        f.edit_duration("4x");
        assert_eq!(f.get(), Raw::Float(240.0));
        f.edit_duration("100 hours");
        assert_eq!(f.get(), Raw::Float(86400.0));
    }

    #[test]
    fn choices_keep_unknown_values() {
        let mut f = field("engine");
        f.set(Some(&Raw::str("whisper")));
        assert_eq!(f.get(), Raw::str("whisper"));
        f.set(Some(&Raw::str("future")));
        assert_eq!(f.get(), Raw::str("future"));
        assert_eq!(f.choices.len(), 5);
    }

    #[test]
    fn combo_maps_labels_back() {
        let mut f = field("model");
        f.set(Some(&Raw::str("auto")));
        assert_eq!(f.get(), Raw::str("auto"));
        f.val = Val::Text(" auto (pick for this hardware) ".into());
        assert_eq!(f.get(), Raw::str("auto"));
        f.val = Val::Text("custom/model".into());
        assert_eq!(f.get(), Raw::str("custom/model"));
    }

    #[test]
    fn text_kinds_round_trip() {
        let mut f = field("word_fixes");
        f.set(Some(&str_map(vec![(
            "wild dictate".into(),
            "wl-dictate".into(),
        )])));
        assert_eq!(f.text(), "wild dictate -> wl-dictate");
        f.val = Val::Text("a  b -> c\nbad\n".into());
        assert_eq!(f.get(), str_map(vec![("a b".into(), "c".into())]));
        let mut l = field("typing.electron_app_classes");
        l.val = Val::Text(" x \n\ny".into());
        assert_eq!(l.get(), Raw::List(vec![Raw::str("x"), Raw::str("y")]));
    }
}
