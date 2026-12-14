//! `wldictate/httpclient.py` (multipart upload) and `wldictate/cloud.py`
//! bindings. HTTP failures raise `NativeHttpError(message, status)`; the
//! shims turn it into `httpclient.HttpError`.

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde_json::{Map, Value};
use wldictate_engines::{cloud, http};

use crate::convert::with_audio;

create_exception!(wldictate_native, NativeHttpError, PyException);

fn http_err(e: http::HttpError) -> PyErr {
    NativeHttpError::new_err((e.message, e.status))
}

fn to_py<'py>(py: Python<'py>, reply: Map<String, Value>) -> PyResult<Bound<'py, PyAny>> {
    // serde_json text -> Python json.loads keeps types (int vs float) exact.
    let text = Value::Object(reply).to_string();
    py.import("json")?.call_method1("loads", (text,))
}

/// `httpclient.post_multipart`: fields, `{name: (filename, bytes, type)}`.
#[pyfunction]
#[pyo3(signature = (url, fields, files, headers, timeout_s))]
fn http_post_multipart<'py>(
    py: Python<'py>,
    url: &str,
    fields: Vec<(String, String)>,
    files: Vec<(String, String, Vec<u8>, String)>,
    headers: Vec<(String, String)>,
    timeout_s: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let parts: Vec<http::FilePart<'_>> = files
        .iter()
        .map(|(field, filename, content, ctype)| http::FilePart {
            field,
            filename,
            content,
            content_type: ctype,
        })
        .collect();
    let reply = py
        .detach(|| http::post_multipart(url, &fields, &parts, &headers, timeout_s))
        .map_err(http_err)?;
    to_py(py, reply)
}

/// One transcription upload (with one retry) -> reply JSON.
#[pyfunction]
fn cloud_post<'py>(
    py: Python<'py>,
    url: &str,
    api_key: &str,
    fields: Vec<(String, String)>,
    wav: &[u8],
    timeout_s: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let reply = py
        .detach(|| cloud::post(url, api_key, &fields, wav, timeout_s))
        .map_err(http_err)?;
    to_py(py, reply)
}

#[pyfunction]
fn cloud_encode_wav<'py>(audio: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
    let wav = with_audio(audio, cloud::encode_wav)?;
    Ok(PyBytes::new(audio.py(), &wav))
}

/// WAV bytes around int16 PCM (`bytes`, native endian).
#[pyfunction]
fn cloud_wav_from_pcm<'py>(py: Python<'py>, pcm: &[u8]) -> Bound<'py, PyBytes> {
    let samples: Vec<i16> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_ne_bytes(*c))
        .collect();
    PyBytes::new(py, &cloud::wav_from_pcm(&samples))
}

#[pyfunction]
fn cloud_text_to_words(text: &str, duration_s: f64) -> Vec<(String, f64, f64)> {
    cloud::text_to_words(text, duration_s)
}

/// Retry backoff (seconds, jitter included) before retry `attempt`.
#[pyfunction]
fn http_backoff(attempt: u32) -> f64 {
    http::backoff(attempt)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("NativeHttpError", py.get_type::<NativeHttpError>())?;
    m.add_function(wrap_pyfunction!(http_post_multipart, m)?)?;
    m.add_function(wrap_pyfunction!(http_backoff, m)?)?;
    m.add_function(wrap_pyfunction!(cloud_post, m)?)?;
    m.add_function(wrap_pyfunction!(cloud_encode_wav, m)?)?;
    m.add_function(wrap_pyfunction!(cloud_wav_from_pcm, m)?)?;
    m.add_function(wrap_pyfunction!(cloud_text_to_words, m)?)?;
    m.add("HTTP_USER_AGENT", http::USER_AGENT)?;
    Ok(())
}
