//! `wldictate/audio.py` bindings: resamplers, device queries and capture.
//! Sample blocks cross as `bytearray`s of float32 (float64 for taps); the
//! shim wraps them with `np.frombuffer` (writable, no extra copy).

use std::time::Duration;

use pyo3::exceptions::{PyRuntimeError, PyZeroDivisionError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes};
use wldictate_core::audio as core;
use wldictate_io::audio as io;

use crate::convert::with_audio;

fn f32_bytes<'py>(py: Python<'py>, data: &[f32]) -> Bound<'py, PyByteArray> {
    let raw: Vec<u8> = data.iter().flat_map(|x| x.to_ne_bytes()).collect();
    PyByteArray::new(py, &raw)
}

fn f64_bytes<'py>(py: Python<'py>, data: &[f64]) -> Bound<'py, PyBytes> {
    let raw: Vec<u8> = data.iter().flat_map(|x| x.to_ne_bytes()).collect();
    PyBytes::new(py, &raw)
}

/// Windowed-sinc low-pass FIR taps (float64 bytes).
#[pyfunction]
fn lowpass_taps(py: Python<'_>, numtaps: usize, cutoff: f64) -> Bound<'_, PyBytes> {
    f64_bytes(py, &core::lowpass_taps(numtaps, cutoff))
}

/// Integer-factor decimation: stateful FIR low-pass + strided pick.
#[pyclass(module = "wldictate_native")]
struct FirDecimator(core::FirDecimator);

#[pymethods]
impl FirDecimator {
    #[classattr]
    const NUMTAPS: usize = core::FirDecimator::NUMTAPS;

    #[new]
    fn new(factor: usize) -> PyResult<Self> {
        if factor == 0 {
            return Err(PyZeroDivisionError::new_err("float division by zero"));
        }
        Ok(Self(core::FirDecimator::new(factor)))
    }

    fn taps<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        f64_bytes(py, &self.0.taps())
    }

    fn process<'py>(&mut self, chunk: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyByteArray>> {
        let out = with_audio(chunk, |c| self.0.process(c))?;
        Ok(f32_bytes(chunk.py(), &out))
    }
}

/// Phase-continuous linear interpolation for arbitrary ratios (fallback).
#[pyclass(module = "wldictate_native")]
struct LinearResampler(core::LinearResampler);

#[pymethods]
impl LinearResampler {
    #[new]
    fn new(in_rate: f64) -> Self {
        Self(core::LinearResampler::new(in_rate))
    }

    fn process<'py>(&mut self, chunk: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyByteArray>> {
        let out = with_audio(chunk, |c| self.0.process(c))?;
        Ok(f32_bytes(chunk.py(), &out))
    }
}

/// `(name, hostapi, max_input_channels, default_samplerate)` per device.
type Device = (String, i32, i32, f64);

fn device_tuple(d: io::DeviceInfo) -> Device {
    (
        d.name,
        d.hostapi,
        d.max_input_channels,
        d.default_samplerate,
    )
}

/// All PortAudio devices. RuntimeError: PortAudio unavailable.
#[pyfunction]
fn audio_devices(py: Python<'_>) -> PyResult<Vec<Device>> {
    let list = py.detach(io::devices).map_err(PyRuntimeError::new_err)?;
    Ok(list.into_iter().map(device_tuple).collect())
}

/// `sd.query_devices(device, "input")` (None: the default input).
#[pyfunction]
#[pyo3(signature = (device=None))]
fn audio_input_device(py: Python<'_>, device: Option<i32>) -> PyResult<Device> {
    py.detach(|| io::input_device(device))
        .map(device_tuple)
        .map_err(PyRuntimeError::new_err)
}

/// Input device index for a (partial) name; None: no match.
#[pyfunction]
fn audio_resolve_name(py: Python<'_>, name: &str) -> PyResult<Option<i32>> {
    py.detach(|| io::resolve_name(name))
        .map_err(PyRuntimeError::new_err)
}

/// `(index, name, default rate)` of every input device.
#[pyfunction]
fn audio_list_inputs(py: Python<'_>) -> Vec<(i32, String, i64)> {
    py.detach(io::list_inputs)
}

/// Queue capacity in 512-sample chunks for `AUDIO_QUEUE_MAX_SECONDS`.
#[pyfunction]
fn audio_queue_chunks(rate: f64) -> usize {
    core::queue_chunks(rate)
}

/// Bounded-queue microphone capture yielding 512-sample 16 kHz frames.
#[pyclass(module = "wldictate_native", frozen)]
struct AudioCaptureCore(io::Capture);

#[pymethods]
impl AudioCaptureCore {
    #[new]
    #[pyo3(signature = (device=None))]
    fn new(device: Option<i32>) -> Self {
        Self(io::Capture::new(device))
    }

    /// RuntimeError("could not open audio input: ...") when no rate opens.
    fn start(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.0.start())
            .map_err(PyRuntimeError::new_err)
    }

    fn stop(&self, py: Python<'_>) {
        py.detach(|| self.0.stop());
    }

    #[getter]
    fn active(&self) -> bool {
        self.0.active()
    }

    #[getter]
    fn device(&self) -> Option<i32> {
        self.0.device()
    }

    #[getter]
    fn sample_rate_in(&self) -> u32 {
        self.0.sample_rate_in()
    }

    #[getter]
    fn device_name(&self) -> Option<String> {
        self.0.device_name()
    }

    fn take_dropped(&self) -> u64 {
        self.0.take_dropped()
    }

    fn flush(&self) {
        self.0.flush();
    }

    /// Frames (n × 512 float32, as bytes) after waiting up to `timeout` s.
    fn get_frames<'py>(&self, py: Python<'py>, timeout: f64) -> Bound<'py, PyByteArray> {
        let wait = Duration::try_from_secs_f64(timeout).unwrap_or(Duration::ZERO);
        let frames = py.detach(|| self.0.get_frames(wait));
        f32_bytes(py, &frames.concat())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(lowpass_taps, m)?)?;
    m.add_function(wrap_pyfunction!(audio_devices, m)?)?;
    m.add_function(wrap_pyfunction!(audio_input_device, m)?)?;
    m.add_function(wrap_pyfunction!(audio_resolve_name, m)?)?;
    m.add_function(wrap_pyfunction!(audio_list_inputs, m)?)?;
    m.add_function(wrap_pyfunction!(audio_queue_chunks, m)?)?;
    m.add_class::<FirDecimator>()?;
    m.add_class::<LinearResampler>()?;
    m.add_class::<AudioCaptureCore>()?;
    m.add("AUDIO_QUEUE_MAX_SECONDS", core::QUEUE_MAX_SECONDS)?;
    Ok(())
}
