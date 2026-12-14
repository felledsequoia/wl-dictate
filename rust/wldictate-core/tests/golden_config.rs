//! `Config.from_dict` against the removed Python reference
//! (`tests/py_reference/config.py` at main 61078c6): the cases of
//! `tests/test_config.py` plus seeded random configs from the generator of
//! `tests/test_native_parity.py` (JSON-representable values only). [REH][IV]

use serde_json::Value;
use wldictate_core::config::normalize;
use wldictate_core::config::raw::{Key, Map, Raw};

fn to_raw(v: &Value) -> Raw {
    match v {
        Value::Null => Raw::None,
        Value::Bool(b) => Raw::Bool(*b),
        Value::Number(n) => n.as_i64().map_or_else(
            || Raw::Float(n.as_f64().unwrap()),
            |i| Raw::Int(i128::from(i)),
        ),
        Value::String(s) => Raw::Str(s.clone()),
        Value::Array(a) => Raw::List(a.iter().map(to_raw).collect()),
        // `{"$m": [[key, value], ...]}`: a dict with its insertion order.
        Value::Object(o) => Raw::Map(
            o["$m"]
                .as_array()
                .expect("$m")
                .iter()
                .map(|kv| (Key::str(kv[0].as_str().unwrap()), to_raw(&kv[1])))
                .collect(),
        ),
    }
}

fn to_json(r: &Raw) -> Value {
    match r {
        Raw::None => Value::Null,
        Raw::Bool(b) => Value::Bool(*b),
        Raw::Int(i) => Value::from(i64::try_from(*i).expect("i64")),
        Raw::Float(f) => serde_json::Number::from_f64(*f).map_or(Value::Null, Value::Number),
        Raw::Str(s) => Value::String(s.clone()),
        Raw::List(l) => Value::Array(l.iter().map(to_json).collect()),
        Raw::Map(m) => map_json(m),
        Raw::BigInt(_) | Raw::Other => panic!("not JSON: {r:?}"),
    }
}

fn map_json(m: &Map) -> Value {
    Value::Object(
        m.iter()
            .map(|(k, v)| (k.text.clone(), to_json(v)))
            .collect(),
    )
}

fn golden() -> Value {
    serde_json::from_str(include_str!("fixtures/golden_config.json")).expect("golden_config.json")
}

#[test]
fn from_dict_matches_python() {
    let g = golden();
    let cases = g["cases"].as_array().unwrap();
    assert!(cases.len() > 200);
    for case in cases {
        let n = normalize(&to_raw(&case["raw"]));
        assert_eq!(
            map_json(&n.config),
            case["config"],
            "config for {}",
            case["raw"]
        );
        let want: Vec<&str> = case["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w.as_str().unwrap())
            .collect();
        assert_eq!(n.warnings, want, "warnings for {}", case["raw"]);
    }
}

#[test]
fn defaults_match_python_and_round_trip_without_warnings() {
    let g = golden();
    let n = normalize(&to_raw(&enc_defaults(&g["defaults"])));
    assert!(n.warnings.is_empty(), "{:?}", n.warnings);
    assert_eq!(map_json(&n.config), g["defaults"]);
}

#[test]
fn spot_checks_from_the_pytest_suite() {
    let g = golden();
    let find = |raw: Value| {
        g["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["raw"] == raw)
            .unwrap_or_else(|| panic!("fixed case missing: {raw}"))
            .clone()
    };
    let c = find(serde_json::json!({"$m": [["streaming", {"$m": [["infer_interval_s", 99.0]]}]]}));
    assert_eq!(c["config"]["streaming"]["infer_interval_s"], 0.5);
    assert!(!c["warnings"].as_array().unwrap().is_empty());
    let c = find(serde_json::json!({"$m": [["typing", {"$m": [["mode", "commit"]]}]]}));
    assert_eq!(c["config"]["typing"]["mode"], "commit");
    assert!(c["warnings"].as_array().unwrap().is_empty());
    let c = find(serde_json::json!({"$m": [["contextual", {"$m": [["profile", "chaos"]]}]]}));
    assert_eq!(c["config"]["contextual"]["profile"], "local");
}

/// Plain JSON object -> the `$m` encoding (key order is not significant
/// for the defaults: `serde_json` sorts keys, so compare as sets below).
fn enc_defaults(v: &Value) -> Value {
    match v {
        Value::Object(o) => {
            serde_json::json!({"$m": o.iter().map(|(k, x)| serde_json::json!([k, enc_defaults(x)])).collect::<Vec<_>>()})
        }
        Value::Array(a) => Value::Array(a.iter().map(enc_defaults).collect()),
        other => other.clone(),
    }
}
