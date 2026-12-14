//! Golden corpora from the removed Python reference implementation
//! (`tests/py_reference/*` at main 61078c6), produced with the same seeds
//! and generators as the former `tests/test_native_parity.py`. They pin the
//! Rust text logic to the Python behaviour it was ported from. [REH][CA]

use std::collections::HashSet;

use serde_json::Value;
use wldictate_core::commands::{match_command, strip_literal};
use wldictate_core::lexicon::{LexiconMatcher, letters};
use wldictate_core::phonetic::{edit_distance, phonetic_key, similarity};
use wldictate_core::textproc::{TextFormatter, clean_text};
use wldictate_core::wordfix::{WordFixer, format_rules, parse_rules};

fn golden() -> Value {
    let text = include_str!("fixtures/golden_text.json");
    serde_json::from_str(text).expect("golden_text.json")
}

fn s(v: &Value) -> &str {
    v.as_str().expect("string")
}

fn pairs(v: &Value) -> Vec<(String, String)> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| (s(&p[0]).to_owned(), s(&p[1]).to_owned()))
        .collect()
}

fn opt(v: &Value) -> Option<&str> {
    v.as_str()
}

#[test]
fn commands_match_python() {
    let g = golden();
    for c in g["commands"].as_array().unwrap() {
        let t = s(&c[0]);
        assert_eq!(match_command(t), opt(&c[1]), "match_command({t:?})");
        assert_eq!(
            strip_literal(t).as_deref(),
            opt(&c[2]),
            "strip_literal({t:?})"
        );
    }
}

#[test]
fn phonetic_key_matches_python() {
    for c in golden()["phonetic_key"].as_array().unwrap() {
        assert_eq!(phonetic_key(s(&c[0])), s(&c[1]), "{:?}", c[0]);
    }
}

#[test]
fn edit_distance_and_similarity_match_python() {
    for c in golden()["edit"].as_array().unwrap() {
        let (a, b) = (s(&c[0]), s(&c[1]));
        let limit = c[2].as_u64().map(|n| n as usize);
        assert_eq!(
            edit_distance(a, b, limit) as u64,
            c[3].as_u64().unwrap(),
            "edit_distance({a:?}, {b:?}, {limit:?})"
        );
        assert_eq!(
            similarity(a, b),
            c[4].as_f64().unwrap(),
            "similarity({a:?}, {b:?})"
        );
    }
}

#[test]
fn wordfixer_matches_python() {
    for case in golden()["wordfix"].as_array().unwrap() {
        let fixer = WordFixer::new(pairs(&case["rules"]));
        assert_eq!(
            fixer.rules(),
            pairs(&case["parsed"]),
            "rules {:?}",
            case["rules"]
        );
        for t in case["texts"].as_array().unwrap() {
            assert_eq!(
                fixer.apply(s(&t[0])),
                s(&t[1]),
                "rules {:?} text {:?}",
                case["rules"],
                t[0]
            );
        }
    }
}

#[test]
fn wordfix_rule_text_matches_python() {
    for c in golden()["parse_rules"].as_array().unwrap() {
        let parsed = parse_rules(s(&c[0]));
        assert_eq!(parsed, pairs(&c[1]), "parse_rules({:?})", c[0]);
        assert_eq!(
            format_rules(&parsed),
            s(&c[2]),
            "format_rules of {:?}",
            c[0]
        );
    }
}

#[test]
fn lexicon_matches_python() {
    let g = golden();
    let frequent: HashSet<String> = g["lexicon_frequent"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| s(w).to_owned())
        .collect();
    for case in g["lexicon"].as_array().unwrap() {
        let entries: Vec<&str> = case["entries"].as_array().unwrap().iter().map(s).collect();
        let common: HashSet<String> = case["common"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| s(w).to_owned())
            .collect();
        let m = LexiconMatcher::new(entries.clone(), common, frequent.clone());
        assert_eq!(
            m.size() as u64,
            case["size"].as_u64().unwrap(),
            "{entries:?}"
        );
        for t in case["texts"].as_array().unwrap() {
            assert_eq!(m.apply(s(&t[0])), s(&t[1]), "{entries:?} on {:?}", t[0]);
        }
    }
}

#[test]
fn letters_match_python() {
    for c in golden()["letters"].as_array().unwrap() {
        assert_eq!(letters(s(&c[0])), s(&c[1]), "{:?}", c[0]);
    }
}

#[test]
fn clean_text_matches_python() {
    for c in golden()["clean_text"].as_array().unwrap() {
        let start = c[1].as_bool().unwrap();
        assert_eq!(
            clean_text(s(&c[0]), start),
            s(&c[2]),
            "{:?} start={start}",
            c[0]
        );
    }
}

#[test]
fn text_formatter_sequences_match_python() {
    let g = golden();
    let fixer = WordFixer::new(pairs(&g["formatter"]["fix_rules"]));
    for case in g["formatter"]["seqs"].as_array().unwrap() {
        let mut f = TextFormatter::new(
            case["trailing"].as_bool().unwrap(),
            case["capitalize"].as_bool().unwrap(),
        );
        let fix = case["fix"].as_bool().unwrap();
        let apply = |t: String| Ok::<_, ()>(if fix { fixer.apply(&t) } else { t });
        let ops = case["ops"].as_array().unwrap();
        for (op, want) in ops.iter().zip(case["results"].as_array().unwrap()) {
            let arg = s_or_empty(&op[1]);
            let got = match s(&op[0]) {
                "format_delta" => Some(f.format_delta(arg, apply).unwrap()),
                "peek" => Some(f.peek(arg, apply).unwrap()),
                "on_utterance_start" => {
                    f.on_utterance_start();
                    None
                }
                "end_utterance" => Some(f.end_utterance()),
                "terminal" => Some(f.terminal(arg)),
                "set_lead" => {
                    f.set_lead(arg);
                    None
                }
                "reseed" => {
                    f.reseed(arg);
                    None
                }
                other => panic!("unknown op {other}"),
            };
            assert_eq!(got.as_deref(), opt(want), "case {case} op {op}");
        }
    }
}

fn s_or_empty(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}
