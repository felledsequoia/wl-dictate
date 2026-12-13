//! Shared conversions: audio buffers and `transcriber.Word` objects.

use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
use wldictate_core::word::Word;

/// Runs `f` on a float32 audio buffer (numpy array, memoryview, ...):
/// in place when C-contiguous, else on a copy.
pub fn with_audio<R>(obj: &Bound<'_, PyAny>, f: impl FnOnce(&[f32]) -> R) -> PyResult<R> {
    let py = obj.py();
    let buf = PyBuffer::<f32>::get(obj)?;
    if let Some(ptr) = buf.as_slice_ptr() {
        // SAFETY: the buffer stays alive while `buf` is held. We hold the
        // GIL and run no Python code inside `f`, so nothing that needs the
        // GIL can write it meanwhile; the app never writes a decode window
        // from a GIL-free thread.
        return Ok(f(unsafe { ptr.as_ref() }));
    }
    Ok(f(&buf.to_vec(py)?))
}

/// A `transcriber.Word` (anything with text/start/end/prob attributes).
pub fn word(obj: &Bound<'_, PyAny>) -> PyResult<Word> {
    Ok(Word {
        text: obj.getattr("text")?.extract()?,
        start: obj.getattr("start")?.extract()?,
        end: obj.getattr("end")?.extract()?,
        prob: obj.getattr("prob")?.extract()?,
    })
}

pub fn words(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Word>> {
    obj.try_iter()?.map(|w| word(&w?)).collect()
}
