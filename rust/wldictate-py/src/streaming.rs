//! `wldictate/streaming.py` binding: `StreamingSession`.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use wldictate_core::streaming::{self as core, Options, Session, ThreadExecutor};

use crate::convert;
use crate::streaming_host::{
    DecodeFuture, PyDecoder, PyExec, PyHandle, PyHost, PyJob, PyTimer, np_array, py_words,
};

/// One engine instance per audio session; handles many utterances.
/// `dict`: tests monkeypatch methods on instances, as on the Python class.
#[pyclass(module = "wldictate_native", dict)]
struct StreamingSession {
    inner: Session<PyHost, PyExec>,
    transcriber: Py<PyAny>,
}

/// `wldictate.streaming.<name>`: the module globals the recorder patches.
fn streaming_global<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    py.import("wldictate.streaming")?.getattr(name)
}

/// The decode pool: `_pool` factory, a patched module `ThreadPoolExecutor`,
/// or the native thread.
fn make_pool(py: Python<'_>, factory: Option<Bound<'_, PyAny>>) -> PyResult<PyExec> {
    let factory = match factory {
        Some(f) => Some(f),
        None => {
            let patched = streaming_global(py, "ThreadPoolExecutor")?;
            let real = py
                .import("concurrent.futures")?
                .getattr("ThreadPoolExecutor")?;
            (!patched.is(&real)).then_some(patched)
        }
    };
    let Some(f) = factory else {
        return Ok(PyExec::Native(ThreadExecutor::new()));
    };
    let kw = PyDict::new(py);
    kw.set_item("max_workers", 1)?;
    kw.set_item("thread_name_prefix", "decode")?;
    Ok(PyExec::Py(f.call((), Some(&kw))?.unbind()))
}

fn handle_tuple(py: Python<'_>, h: Option<&(PyHandle, u64)>) -> PyResult<Py<PyAny>> {
    match h {
        None => Ok(py.None()),
        Some((h, id)) => Ok(PyTuple::new(
            py,
            [h.to_py(py)?, id.into_pyobject(py)?.into_any().unbind()],
        )?
        .into_any()
        .unbind()),
    }
}

#[pymethods]
impl StreamingSession {
    #[new]
    #[pyo3(signature = (
        transcriber, formatter, emitter, *,
        infer_interval_s=0.5, min_infer_interval_s=None, min_new_audio_s=0.3,
        max_buffer_s=12.0, min_speech_s=0.3, streaming_enabled=true, correcting=false,
        tail_confidence_min=0.3, verify_trims=false, audio_context_s=0.0, hold_period_s=0.0,
        on_commit=None, on_error=None, clock=None, _pool=None, _timer=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        transcriber: Py<PyAny>,
        formatter: Py<PyAny>,
        emitter: Py<PyAny>,
        infer_interval_s: f64,
        min_infer_interval_s: Option<f64>,
        min_new_audio_s: f64,
        max_buffer_s: f64,
        min_speech_s: f64,
        streaming_enabled: bool,
        correcting: bool,
        tail_confidence_min: f64,
        verify_trims: bool,
        audio_context_s: f64,
        hold_period_s: f64,
        on_commit: Option<Py<PyAny>>,
        on_error: Option<Py<PyAny>>,
        clock: Option<Py<PyAny>>,
        _pool: Option<Bound<'_, PyAny>>,
        _timer: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let opts = Options {
            infer_interval_s,
            min_infer_interval_s,
            min_new_audio_s,
            max_buffer_s,
            min_speech_s,
            streaming_enabled,
            correcting,
            tail_confidence_min,
            verify_trims,
            audio_context_s,
            hold_period_s,
        };
        let clock = match clock {
            Some(c) => c,
            None => py.import("time")?.getattr("monotonic")?.unbind(),
        };
        let timer = match _timer {
            Some(t) => t,
            None => streaming_global(py, "time")?.unbind(),
        };
        let host = PyHost {
            formatter,
            emitter,
            on_commit,
            on_error,
            clock,
        };
        let pool = make_pool(py, _pool)?;
        let decoder = Arc::new(PyDecoder(transcriber.clone_ref(py)));
        let inner = Session::new(host, pool, decoder, Arc::new(PyTimer(timer)), &opts)?;
        Ok(Self { inner, transcriber })
    }

    /// Begin an utterance; `carry` marks a seamless long-speech rollover.
    #[pyo3(signature = (carry=false))]
    fn start_utterance(&mut self, carry: bool) -> PyResult<()> {
        self.inner.start_utterance(carry)
    }

    fn feed(&mut self, py: Python<'_>, frames: Bound<'_, PyAny>) -> PyResult<()> {
        if !self.inner.accepts_audio() || !frames.is_truthy()? {
            return Ok(());
        }
        let asarray = py.import("numpy")?.getattr("asarray")?;
        for frame in frames.try_iter()? {
            let frame = asarray.call1((frame?, "float32"))?;
            convert::with_audio(&frame, |a| self.inner.feed_frame(a))?;
        }
        Ok(())
    }

    fn tick(&mut self) -> PyResult<()> {
        self.inner.tick()
    }

    /// Start the final decode early (gate says the utterance probably ended).
    fn speculate_final(&mut self) -> PyResult<()> {
        self.inner.speculate_final()
    }

    /// Speech resumed: the speculative final no longer covers the audio.
    fn cancel_speculation(&mut self) {
        self.inner.cancel_speculation();
    }

    /// End the current utterance; the synced final text in correcting mode.
    fn finalize(&mut self) -> PyResult<Option<String>> {
        self.inner.finalize()
    }

    /// Drop a held full stop: its utterance was rewritten.
    fn discard_pending_period(&mut self) {
        self.inner.discard_pending_period();
    }

    /// Session teardown; finalizes any in-flight utterance first.
    fn stop(&mut self) -> PyResult<()> {
        self.inner.stop()
    }

    // ── Internals the Python tests reach into ────────────────────────────

    #[getter]
    fn _inflight(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        handle_tuple(py, self.inner.inflight())
    }

    #[getter]
    fn _speculative(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        handle_tuple(py, self.inner.speculative())
    }

    #[getter]
    fn _buffer<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        np_array(py, self.inner.buffer())
    }

    #[getter]
    fn _trimmed_raw(&self) -> String {
        self.inner.trimmed_raw().to_string()
    }

    #[getter]
    fn _transcriber(&self, py: Python<'_>) -> Py<PyAny> {
        self.transcriber.clone_ref(py)
    }

    #[setter(_transcriber)]
    fn set_transcriber(&mut self, py: Python<'_>, t: Py<PyAny>) {
        let decoder = Arc::new(PyDecoder(t.clone_ref(py)));
        self.inner.shared().set_decoder(decoder);
        self.transcriber = t;
    }

    #[getter]
    fn _emitter(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner.host.emitter.clone_ref(py)
    }

    #[setter(_emitter)]
    fn set_emitter(&mut self, e: Py<PyAny>) {
        self.inner.host.emitter = e;
    }

    #[getter]
    fn _on_error(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.inner.host.on_error.as_ref().map(|f| f.clone_ref(py))
    }

    #[setter(_on_error)]
    fn set_on_error(&mut self, f: Option<Py<PyAny>>) {
        self.inner.host.on_error = f;
    }

    /// Drop the prepended context words; record the context verdict.
    #[pyo3(signature = (words, utt_id, offset_samples, *, set_verdict=true, dup=None))]
    fn _split_context<'py>(
        &self,
        py: Python<'py>,
        words: Bound<'py, PyAny>,
        utt_id: u64,
        offset_samples: usize,
        set_verdict: bool,
        dup: Option<&str>,
    ) -> PyResult<Bound<'py, pyo3::types::PyList>> {
        let words = convert::words(&words)?;
        let out =
            self.inner
                .shared()
                .split_context(words, utt_id, offset_samples, set_verdict, dup);
        py_words(py, &out)
    }
}

/// `_normalize`: compare words by content, not rendering.
#[pyfunction]
fn streaming_normalize(text: &str) -> String {
    core::normalize(text)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<StreamingSession>()?;
    m.add_class::<DecodeFuture>()?;
    m.add_class::<PyJob>()?;
    m.add_function(wrap_pyfunction!(streaming_normalize, m)?)?;
    m.add("FINAL_DECODE_TIMEOUT_S", core::FINAL_DECODE_TIMEOUT_S)?;
    Ok(())
}
