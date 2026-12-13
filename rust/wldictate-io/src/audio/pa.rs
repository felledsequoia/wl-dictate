//! PortAudio, loaded at run time from `libportaudio.so.2` (the library
//! `sounddevice` uses), so a missing PortAudio only breaks capture, not
//! the import of the native module. Calls mirror `sounddevice`: the same
//! stream parameters, error texts and device-info fields.

use std::ffi::{CStr, c_char, c_int, c_long, c_ulong, c_void};
use std::sync::OnceLock;

use libloading::Library;

pub const PA_FLOAT32: c_ulong = 0x0000_0001;
const PA_UNANTICIPATED_HOST_ERROR: c_int = -9999;
const PA_HOST_API_NOT_FOUND: c_int = -9978;
const PA_NO_DEVICE: c_int = -1;

#[repr(C)]
struct PaDeviceInfo {
    struct_version: c_int,
    name: *const c_char,
    host_api: c_int,
    max_input_channels: c_int,
    max_output_channels: c_int,
    default_low_input_latency: f64,
    default_low_output_latency: f64,
    default_high_input_latency: f64,
    default_high_output_latency: f64,
    default_sample_rate: f64,
}

#[repr(C)]
struct PaHostApiInfo {
    struct_version: c_int,
    type_id: c_int,
    name: *const c_char,
    device_count: c_int,
    default_input_device: c_int,
    default_output_device: c_int,
}

#[repr(C)]
pub struct PaStreamParameters {
    pub device: c_int,
    pub channel_count: c_int,
    pub sample_format: c_ulong,
    pub suggested_latency: f64,
    pub host_api_specific_stream_info: *mut c_void,
}

#[repr(C)]
struct PaStreamInfo {
    struct_version: c_int,
    input_latency: f64,
    output_latency: f64,
    sample_rate: f64,
}

#[repr(C)]
struct PaHostErrorInfo {
    host_api_type: c_int,
    error_code: c_long,
    error_text: *const c_char,
}

pub type PaStreamCallback = unsafe extern "C" fn(
    input: *const c_void,
    output: *mut c_void,
    frames: c_ulong,
    time_info: *const c_void,
    status: c_ulong,
    user: *mut c_void,
) -> c_int;

type OpenStream = unsafe extern "C" fn(
    *mut *mut c_void,
    *const PaStreamParameters,
    *const PaStreamParameters,
    f64,
    c_ulong,
    c_ulong,
    Option<PaStreamCallback>,
    *mut c_void,
) -> c_int;

/// The PortAudio entry points used here.
struct Api {
    _lib: Library,
    initialize: unsafe extern "C" fn() -> c_int,
    error_text: unsafe extern "C" fn(c_int) -> *const c_char,
    host_error: unsafe extern "C" fn() -> *const PaHostErrorInfo,
    host_api_index: unsafe extern "C" fn(c_int) -> c_int,
    host_api_info: unsafe extern "C" fn(c_int) -> *const PaHostApiInfo,
    device_count: unsafe extern "C" fn() -> c_int,
    device_info: unsafe extern "C" fn(c_int) -> *const PaDeviceInfo,
    default_input: unsafe extern "C" fn() -> c_int,
    open_stream: OpenStream,
    start_stream: unsafe extern "C" fn(*mut c_void) -> c_int,
    stop_stream: unsafe extern "C" fn(*mut c_void) -> c_int,
    close_stream: unsafe extern "C" fn(*mut c_void) -> c_int,
    stream_info: unsafe extern "C" fn(*mut c_void) -> *const PaStreamInfo,
}

const LIB: &str = "libportaudio.so.2";

impl Api {
    fn load() -> Result<Self, String> {
        // SAFETY: loading PortAudio runs only its (benign) constructors; the
        // symbols are resolved against the signatures in portaudio.h v19.
        unsafe {
            let lib = Library::new(LIB).map_err(|e| format!("cannot load {LIB}: {e}"))?;
            macro_rules! sym {
                ($name:literal) => {
                    *lib.get(concat!($name, "\0").as_bytes())
                        .map_err(|e| format!("{LIB}: {e}"))?
                };
            }
            Ok(Self {
                initialize: sym!("Pa_Initialize"),
                error_text: sym!("Pa_GetErrorText"),
                host_error: sym!("Pa_GetLastHostErrorInfo"),
                host_api_index: sym!("Pa_HostApiTypeIdToHostApiIndex"),
                host_api_info: sym!("Pa_GetHostApiInfo"),
                device_count: sym!("Pa_GetDeviceCount"),
                device_info: sym!("Pa_GetDeviceInfo"),
                default_input: sym!("Pa_GetDefaultInputDevice"),
                open_stream: sym!("Pa_OpenStream"),
                start_stream: sym!("Pa_StartStream"),
                stop_stream: sym!("Pa_StopStream"),
                close_stream: sym!("Pa_CloseStream"),
                stream_info: sym!("Pa_GetStreamInfo"),
                _lib: lib,
            })
        }
    }
}

fn cstr(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: PortAudio returns NUL-terminated strings it owns.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// Initialized PortAudio (once per process; never terminated, like an
/// imported `sounddevice` until exit). ALSA prints probe noise to stderr
/// during `Pa_Initialize`: fd 2 points at /dev/null meanwhile, as
/// `sounddevice._initialize` does.
fn api() -> Result<&'static Api, String> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let api = Api::load()?;
        let err = with_stderr_silenced(|| unsafe { (api.initialize)() });
        api.check(err, "Error initializing PortAudio")?;
        Ok(api)
    })
    .as_ref()
    .map_err(Clone::clone)
}

fn with_stderr_silenced<R>(f: impl FnOnce() -> R) -> R {
    use rustix::fs::{Mode, OFlags, open};
    use rustix::io::dup;
    use rustix::stdio::{dup2_stderr, stderr};

    let saved = dup(stderr()).ok();
    if saved.is_some()
        && let Ok(null) = open("/dev/null", OFlags::WRONLY | OFlags::CLOEXEC, Mode::empty())
    {
        let _ = dup2_stderr(&null);
    }
    let out = f();
    if let Some(fd) = saved {
        let _ = dup2_stderr(&fd);
    }
    out
}

impl Api {
    /// `sounddevice._check` + `PortAudioError.__str__`.
    fn check(&self, err: c_int, msg: &str) -> Result<c_int, String> {
        if err >= 0 {
            return Ok(err);
        }
        let mut text = cstr(unsafe { (self.error_text)(err) });
        if !msg.is_empty() {
            text = format!("{msg}: {text}");
        }
        text = format!("{text} [PaErrorCode {err}]");
        if err == PA_UNANTICIPATED_HOST_ERROR {
            // SAFETY: valid right after the failing call (this thread).
            let info = unsafe { &*(self.host_error)() };
            let host_api = unsafe { (self.host_api_index)(info.host_api_type) };
            let hostname = if host_api == PA_HOST_API_NOT_FOUND {
                "<host API not found>".to_string()
            } else if host_api < 0 {
                format!("<error getting host API: {host_api}>")
            } else {
                // SAFETY: index validated by PortAudio above.
                cstr(unsafe { (*(self.host_api_info)(host_api)).name })
            };
            text = format!(
                "{text}: '{}' [{hostname} error {}]",
                cstr(info.error_text),
                info.error_code
            );
        }
        Err(text)
    }
}

/// `sounddevice.query_devices()` fields wl-dictate reads.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceInfo {
    pub name: String,
    pub hostapi: i32,
    pub max_input_channels: i32,
    pub default_samplerate: f64,
    pub default_high_input_latency: f64,
}

/// One device (`sd.query_devices(index)`).
pub fn device(index: i32) -> Result<DeviceInfo, String> {
    let api = api()?;
    // SAFETY: PortAudio range-checks the index and returns NULL if invalid.
    let p = unsafe { (api.device_info)(index) };
    if p.is_null() {
        return Err(format!("Error querying device {index}"));
    }
    let d = unsafe { &*p };
    Ok(DeviceInfo {
        name: cstr(d.name),
        hostapi: d.host_api,
        max_input_channels: d.max_input_channels,
        default_samplerate: d.default_sample_rate,
        default_high_input_latency: d.default_high_input_latency,
    })
}

/// All devices (`sd.query_devices()`).
pub fn devices() -> Result<Vec<DeviceInfo>, String> {
    let api = api()?;
    let n = api.check(unsafe { (api.device_count)() }, "")?;
    (0..n).map(device).collect()
}

/// `device`, or the default input device when None (paNoDevice = -1, which
/// then fails to query, as in sounddevice).
pub fn input_index(device: Option<i32>) -> Result<i32, String> {
    match device {
        Some(d) => Ok(d),
        None => Ok(unsafe { (api()?.default_input)() }),
    }
}

/// `sd.query_devices(device, "input")`.
pub fn input_device(device: Option<i32>) -> Result<DeviceInfo, String> {
    let info = device_or_none(input_index(device)?)?;
    if info.max_input_channels < 1 {
        return Err(format!("Not an input device: {:?}", info.name));
    }
    Ok(info)
}

fn device_or_none(index: i32) -> Result<DeviceInfo, String> {
    if index == PA_NO_DEVICE {
        return Err(format!("Error querying device {index}"));
    }
    device(index)
}

/// An open PortAudio stream; closed on drop.
pub struct Stream {
    ptr: *mut c_void,
    pub sample_rate: f64,
}

// SAFETY: PortAudio streams may be stopped/closed from any thread; the
// owner serializes access.
unsafe impl Send for Stream {}

impl Stream {
    /// `sd.InputStream(samplerate, device, channels=1, dtype="float32",
    /// blocksize, callback)` + `start()`.
    ///
    /// # Safety
    /// `user` is handed to `callback` on PortAudio's thread; it must stay
    /// valid (and be what `callback` expects) until the stream is dropped.
    pub unsafe fn open_input(
        device: Option<i32>,
        rate: f64,
        blocksize: u32,
        callback: PaStreamCallback,
        user: *mut c_void,
    ) -> Result<Self, String> {
        let api = api()?;
        let index = input_index(device)?;
        let info = device_or_none(index)?;
        let params = PaStreamParameters {
            device: index,
            channel_count: 1,
            sample_format: PA_FLOAT32,
            suggested_latency: info.default_high_input_latency,
            host_api_specific_stream_info: std::ptr::null_mut(),
        };
        let mut ptr = std::ptr::null_mut();
        // SAFETY: parameters and out-pointer live for the call; the caller
        // keeps `user` alive until the stream is closed.
        let err = unsafe {
            (api.open_stream)(
                &mut ptr,
                &params,
                std::ptr::null(),
                rate,
                c_ulong::from(blocksize),
                0,
                Some(callback),
                user,
            )
        };
        api.check(err, "Error opening InputStream")?;
        let info = unsafe { (api.stream_info)(ptr) };
        let mut stream = Self {
            ptr,
            sample_rate: rate,
        };
        if info.is_null() {
            return Err("Could not obtain stream info".into());
        }
        stream.sample_rate = unsafe { (*info).sample_rate };
        api.check(unsafe { (api.start_stream)(ptr) }, "Error starting stream")?;
        Ok(stream)
    }

    /// Stop and close (errors ignored, as the Python `stop()` does).
    fn close(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        if let Ok(api) = api() {
            // SAFETY: valid stream pointer, closed exactly once.
            unsafe {
                (api.stop_stream)(self.ptr);
                (api.close_stream)(self.ptr);
            }
        }
        self.ptr = std::ptr::null_mut();
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.close();
    }
}
