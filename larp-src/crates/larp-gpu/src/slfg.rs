//! DLSS Frame Generation and Reflex through NVIDIA Streamline: the second
//! frame generation backend, ported from Darner (`darner-gpu::streamline`,
//! its Linux/NVIDIA fork "ultimate"), where it is the path that shows
//! generated frames under Proton.
//!
//! `LARP_FG_BACKEND` picks the backend of DLSS frame generation:
//!
//! - `streamline` (opt-in, never the default): Streamline's `sl.interposer.dll`
//!   and its plugins (`sl.dlss_g.dll`, `sl.reflex.dll`, `sl.pcl.dll`,
//!   `sl.common.dll`, `nvngx_dlssg.dll`) are loaded from a folder
//!   ([`dir`]) when the host device is made; the direct queue is made through
//!   Streamline's device proxy and the swap chain through its DXGI factory
//!   proxy, so the swap chain is Streamline's and DLSS-G generates and paces
//!   the frames itself at each of our presents. Every present is tagged with
//!   the copies of the frame's depth and motion vectors that
//!   [`crate::dlssfg`] takes at the title's upscaler dispatch, and with
//!   constants made from the same camera. Reflex's sleep and PCL markers
//!   ([`crate::reflex`]) go through Streamline (DLSS-G needs them).
//! - `ngx` (the default, on Windows and under Wine alike): larp's own path, NGX's frame generation
//!   evaluated by the layer and paced by its own thread ([`crate::dlssfg`]).
//!
//! `LARP_STREAMLINE_DIR` names the folder; without it the first of
//! `<exe>\streamline` and `<exe>\dlss` that
//! holds `sl.interposer.dll`. `LARP_STREAMLINE_VERIFY=0` skips the
//! signature check of the interposer. `LARP_STREAMLINE_LOG=<folder>`:
//! Streamline's own verbose log there. `LARP_SL_BUFFERS` (2..8, default 4):
//! back buffers of the swap chain while Streamline owns it.
//!
//! How many frames are generated follows the layer's frame generation
//! setting (its menu: 2x to 4x), within what DLSS-G says this card gives.
//! Anything missing leaves our plain present as it was, with a warning.
//! Without `LARP_FG_BACKEND=streamline` nothing of this module runs:
//! [`init`] is not called, nothing is loaded, and every hook in
//! `crate::host`, `crate::dlssfg` and `crate::reflex` sees it as off.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub(crate) mod abi;

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_COLOR_SPACE_TYPE, DXGI_FORMAT, DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};
use windows::core::Interface;

const INTERPOSER: &str = "sl.interposer.dll";
/// The project id NGX is given (engine "custom", no NVIDIA application id).
const PROJECT_ID: &CStr = c"4e1b7a3c-52d9-4f60-8c2e-91a7d3b5f04c";
const ENGINE_VERSION: &CStr = c"larp 0.1";
/// Frame generation wants viewport 0.
const VIEWPORT_FG: u32 = 0;
/// `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`: the state of rest of
/// the input copies of `crate::dlssfg`.
const INPUT_STATE: u32 = 0x40;

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

/// Whether DLSS frame generation goes through Streamline: only with
/// `LARP_FG_BACKEND=streamline` (or `sl`). Unset or anything else: larp's
/// own NGX path, on Windows and under Wine alike. Off while Skodar is the
/// frame generator ([`crate::skodar`] loads Streamline itself, and only one
/// of them may).
pub fn backend_streamline() -> bool {
    if crate::dlssfg::parallel_asked() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if crate::dlssfg::skodar_asked() {
            tracing::info!("frame generation: Skodar is the frame generator; LARP_FG_BACKEND's Streamline backend stays off");
            return false;
        }
        let on = std::env::var("LARP_FG_BACKEND")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .is_some_and(|v| v == "streamline" || v == "sl");
        if on {
            tracing::info!("frame generation: Streamline backend asked for (LARP_FG_BACKEND=streamline)");
        }
        on
    })
}

struct Library(windows_sys::Win32::Foundation::HMODULE);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: this owns the reference LoadLibraryExW took.
        unsafe { windows_sys::Win32::Foundation::FreeLibrary(self.0) };
    }
}

// SAFETY: a module handle.
unsafe impl Send for Library {}
// SAFETY: as above.
unsafe impl Sync for Library {}

struct Sl {
    _library: Library,
    init: abi::SlInit,
    is_feature_supported: abi::SlIsFeatureSupported,
    set_tag_for_frame: abi::SlSetTagForFrame,
    get_feature_requirements: abi::SlGetFeatureRequirements,
    get_feature_version: abi::SlGetFeatureVersion,
    upgrade_interface: abi::SlUpgradeInterface,
    set_constants: abi::SlSetConstants,
    get_native_interface: abi::SlGetNativeInterface,
    get_feature_function: abi::SlGetFeatureFunction,
    get_new_frame_token: abi::SlGetNewFrameToken,
    set_d3d_device: abi::SlSetD3DDevice,
}

static SL: OnceLock<Sl> = OnceLock::new();

#[derive(Default)]
struct Functions {
    dlssg_set_options: Option<abi::SlDlssgSetOptions>,
    dlssg_get_state: Option<abi::SlDlssgGetState>,
    reflex_set_options: Option<abi::SlReflexSetOptions>,
    reflex_get_state: Option<abi::SlReflexGetState>,
    reflex_sleep: Option<abi::SlReflexSleep>,
    pcl_set_marker: Option<abi::SlPclSetMarker>,
}

static FUNCTIONS: OnceLock<Functions> = OnceLock::new();
/// slInit said DLSS-G and Reflex are supported on this adapter.
static SUPPORTED: AtomicBool = AtomicBool::new(false);
/// The device was handed over and the functions found.
static FG_READY: AtomicBool = AtomicBool::new(false);
static REFLEX_READY: AtomicBool = AtomicBool::new(false);
/// Our swap chain is Streamline's proxy.
static SWAP_CHAIN_PROXIED: AtomicBool = AtomicBool::new(false);
/// Why Streamline is not in, for the menu's status.
static WHY_NOT: OnceLock<String> = OnceLock::new();

struct Proxies {
    _device: ID3D12Device,
    queue: ID3D12CommandQueue,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Proxies {}
// SAFETY: as above.
unsafe impl Sync for Proxies {}

static PROXIES: OnceLock<Proxies> = OnceLock::new();

/// Frame generation through Streamline can run: device and swap chain are
/// its proxies.
pub(crate) fn live() -> bool {
    FG_READY.load(Acquire) && SWAP_CHAIN_PROXIED.load(Acquire)
}

/// The device was handed to Streamline for frame generation (its swap chain
/// is made through it when the presenter is made).
pub(crate) fn ready() -> bool {
    FG_READY.load(Acquire)
}

/// Reflex goes through Streamline ([`crate::reflex`]).
pub(crate) fn reflex_ready() -> bool {
    REFLEX_READY.load(Acquire)
}

/// The back buffers of a swap chain Streamline owns.
pub(crate) fn buffers() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("LARP_SL_BUFFERS").ok().and_then(|v| v.trim().parse::<u32>().ok()).filter(|n| (2..=8).contains(n)).unwrap_or(4)
    })
}

/// The folder Streamline is loaded from: `LARP_STREAMLINE_DIR`, else the
/// first of the usual places that holds the interposer.
pub fn dir() -> Option<PathBuf> {
    if let Some(v) = std::env::var_os("LARP_STREAMLINE_DIR").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(v));
    }
    let mut candidates = Vec::new();
    if let Some(exe_dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        candidates.push(exe_dir.join("streamline"));
        candidates.push(exe_dir.join("dlss"));
    }
    if let Some(dlss) = std::env::var_os("LARP_DLSS_PATH").filter(|v| !v.is_empty()) {
        candidates.push(PathBuf::from(dlss));
    }
    candidates.into_iter().find(|d| d.join(INTERPOSER).is_file())
}

/// Loads Streamline and asks for DLSS-G, Reflex and PCL; call once, before
/// the host device is made, and only with [`backend_streamline`] (the
/// caller checks; this checks again). Fails soft: logged, and the plain
/// present stays.
pub(crate) fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if !backend_streamline() {
            return;
        }
        match load_and_init() {
            Ok(()) => {}
            Err(why) => {
                tracing::warn!("Streamline frame generation (LARP_FG_BACKEND=streamline): {why}; larp's own present stays");
                let _ = WHY_NOT.set(why);
            }
        }
    });
}

fn load_and_init() -> Result<(), String> {
    let dir = dir().ok_or_else(|| {
        format!("no {INTERPOSER} found (LARP_STREAMLINE_DIR, <exe>\\streamline, <exe>\\dlss)")
    })?;
    let path = std::path::absolute(dir.join(INTERPOSER)).map_err(|e| e.to_string())?;
    if !path.is_file() {
        return Err(format!("no {INTERPOSER} in {}", dir.display()));
    }
    if std::env::var("LARP_STREAMLINE_VERIFY").is_ok_and(|v| v.trim() == "0") {
        tracing::warn!("Streamline: the interposer's signature is not checked (LARP_STREAMLINE_VERIFY=0)");
    } else {
        verify_signature(&path).map_err(|why| format!("{why}; LARP_STREAMLINE_VERIFY=0 skips the check"))?;
    }
    let loaded = load(&path)?;
    let _ = SL.set(loaded);
    let sl = SL.get().ok_or("Streamline was loaded twice")?;
    let dir_wide = wide(&dir);
    let paths = [dir_wide.as_ptr()];
    let log_dir = std::env::var_os("LARP_STREAMLINE_LOG").filter(|v| !v.is_empty() && v != "0").map(PathBuf::from);
    let log_wide = log_dir.as_deref().map(wide);
    let features = [abi::FEATURE_DLSS_G, abi::FEATURE_REFLEX, abi::FEATURE_PCL];
    let preferences = abi::Preferences {
        base: abi::BaseStructure::new(abi::PREFERENCES, 1),
        show_console: false,
        log_level: if log_dir.is_some() { abi::LOG_VERBOSE } else { abi::LOG_DEFAULT },
        paths_to_plugins: paths.as_ptr(),
        num_paths_to_plugins: 1,
        path_to_logs_and_data: log_wide.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
        allocate_callback: std::ptr::null(),
        release_callback: std::ptr::null(),
        log_message_callback: Some(log_message),
        // No downloads (OTA): only what is in the folder runs.
        flags: abi::DISABLE_CL_STATE_TRACKING
            | abi::DISABLE_DEBUG_TEXT
            | abi::USE_MANUAL_HOOKING
            | abi::USE_DXGI_FACTORY_PROXY
            | abi::USE_FRAME_BASED_RESOURCE_TAGGING,
        features_to_load: features.as_ptr(),
        num_features_to_load: features.len() as u32,
        application_id: 0,
        engine: abi::ENGINE_CUSTOM,
        engine_version: ENGINE_VERSION.as_ptr(),
        project_id: PROJECT_ID.as_ptr(),
        render_api: abi::RENDER_API_D3D12,
    };
    // SAFETY: a filled preferences structure; the library copies what it keeps.
    let code = unsafe { (sl.init)(&preferences, abi::SDK_VERSION) };
    if code != 0 {
        return Err(format!("slInit failed: {} ({code})", abi::result_name(code)));
    }
    let adapter = default_adapter();
    let luid = adapter.as_ref().map(|a| a.1);
    let supported = |feature: u32, name: &str| -> bool {
        let Some(luid) = luid else { return false };
        let info = abi::AdapterInfo {
            base: abi::BaseStructure::new(abi::ADAPTER_INFO, 1),
            device_luid: std::ptr::from_ref(&luid).cast(),
            device_luid_size: size_of_val(&luid) as u32,
            vk_physical_device: std::ptr::null_mut(),
        };
        // SAFETY: an adapter description that lives through the call.
        let code = unsafe { (sl.is_feature_supported)(feature, &info) };
        let needs = requirements(sl, feature);
        if code == abi::RESULT_OK {
            tracing::info!(requirements = needs, "Streamline: {name} is supported on this GPU");
            true
        } else {
            tracing::warn!(requirements = needs, "Streamline: {name} is not supported here: {} ({code})", abi::result_name(code));
            false
        }
    };
    let framegen = supported(abi::FEATURE_DLSS_G, "DLSS Frame Generation");
    let reflex = supported(abi::FEATURE_REFLEX, "Reflex");
    tracing::info!(
        library = %path.display(),
        adapter = adapter.as_ref().map_or("?", |a| a.0.as_str()),
        framegen,
        reflex,
        "Streamline loaded (manual hooking, no downloads)"
    );
    if !(framegen && reflex) {
        return Err("DLSS Frame Generation or Reflex is not supported on this adapter (see above)".into());
    }
    SUPPORTED.store(true, Release);
    Ok(())
}

fn requirements(sl: &Sl, feature: u32) -> String {
    // SAFETY: plain data; pointers null, counts zero.
    let mut r: abi::FeatureRequirements = unsafe { std::mem::zeroed() };
    r.base = abi::BaseStructure::new(abi::FEATURE_REQUIREMENTS, 2);
    // SAFETY: a structure to fill.
    if unsafe { (sl.get_feature_requirements)(feature, &mut r) } != 0 {
        return "?".into();
    }
    format!(
        "OS {} (needs {}), driver {} (needs {}){}{}",
        r.os_version_detected,
        r.os_version_required,
        r.driver_version_detected,
        r.driver_version_required,
        if r.flags & abi::REQUIRES_HARDWARE_SCHEDULING != 0 { ", hardware GPU scheduling" } else { "" },
        if r.flags & abi::REQUIRES_VSYNC_OFF != 0 { ", v-sync off" } else { "" },
    )
}

fn default_adapter() -> Option<(String, windows::Win32::Foundation::LUID)> {
    // SAFETY: plain factory and adapter queries.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let adapter = factory.EnumAdapters1(0).ok()?;
        let desc = adapter.GetDesc1().ok()?;
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        Some((String::from_utf16_lossy(&desc.Description[..len]), desc.AdapterLuid))
    }
}

unsafe extern "C" fn log_message(kind: u32, message: *const c_char) {
    if message.is_null() {
        return;
    }
    // SAFETY: a NUL-terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    // (Every plugin in the folder that was not asked for says so.)
    if text.contains("since it is was not requested by the host") {
        return;
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    match kind {
        abi::LOG_ERROR | abi::LOG_WARN => {
            // A bound: Streamline repeats itself every frame when unhappy.
            let n = SAID.fetch_add(1, Relaxed);
            if n < 200 || n.is_multiple_of(1000) {
                if kind == abi::LOG_ERROR {
                    tracing::error!(target: "streamline", "{text}");
                } else {
                    tracing::warn!(target: "streamline", "{text}");
                }
            }
        }
        _ => tracing::debug!(target: "streamline", "{text}"),
    }
}

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// The interposer is NVIDIA's, by its Authenticode signature.
pub(crate) fn verify_signature(path: &Path) -> Result<(), String> {
    use windows_sys::Win32::Security::WinTrust::*;
    let file = wide(path);
    let mut info = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: file.as_ptr(),
        hFile: std::ptr::null_mut(),
        pgKnownSubject: std::ptr::null_mut(),
    };
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut info },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: filled structures that live through both calls.
    let code = unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: as above; closes the state the first call opened.
    unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    if code == 0 {
        Ok(())
    } else {
        Err(format!(
            "{} is not validly signed ({:#x})",
            path.display(),
            code as u32
        ))
    }
}

fn load(path: &Path) -> Result<Sl, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let file = wide(path);
    // Its own folder and System32 only, never the current folder.
    // SAFETY: a NUL-terminated full path.
    let module =
        unsafe { LoadLibraryExW(file.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) };
    if module.is_null() {
        return Err(format!("{INTERPOSER} did not load ({})", std::io::Error::last_os_error()));
    }
    let library = Library(module);
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{INTERPOSER} has no {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: the export of that name has the header's signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    Ok(Sl {
        init: get!(c"slInit", abi::SlInit),
        is_feature_supported: get!(c"slIsFeatureSupported", abi::SlIsFeatureSupported),
        set_tag_for_frame: get!(c"slSetTagForFrame", abi::SlSetTagForFrame),
        get_feature_requirements: get!(c"slGetFeatureRequirements", abi::SlGetFeatureRequirements),
        get_feature_version: get!(c"slGetFeatureVersion", abi::SlGetFeatureVersion),
        upgrade_interface: get!(c"slUpgradeInterface", abi::SlUpgradeInterface),
        set_constants: get!(c"slSetConstants", abi::SlSetConstants),
        get_native_interface: get!(c"slGetNativeInterface", abi::SlGetNativeInterface),
        get_feature_function: get!(c"slGetFeatureFunction", abi::SlGetFeatureFunction),
        get_new_frame_token: get!(c"slGetNewFrameToken", abi::SlGetNewFrameToken),
        set_d3d_device: get!(c"slSetD3DDevice", abi::SlSetD3DDevice),
        _library: library,
    })
}

fn log_version(sl: &Sl, feature: u32, name: &str) {
    let mut version = abi::FeatureVersion {
        base: abi::BaseStructure::new(abi::FEATURE_VERSION, 1),
        version_sl: abi::Version::default(),
        version_ngx: abi::Version::default(),
    };
    // SAFETY: a structure to fill.
    let code = unsafe { (sl.get_feature_version)(feature, &mut version) };
    if code == 0 {
        tracing::info!(streamline = %version.version_sl, ngx = %version.version_ngx, "Streamline: {name} loaded");
    }
}

/// The host device is made: it is handed to Streamline, and the direct
/// queue is made through Streamline's device proxy. The native queue behind
/// that proxy is returned for the host's own submissions (the swap chain is
/// made on the proxy, [`swap_chain_factory`]); `None`: the host makes its
/// queue as before.
pub(crate) fn device_made(device: &ID3D12Device) -> Option<ID3D12CommandQueue> {
    if !SUPPORTED.load(Acquire) {
        return None;
    }
    let sl = SL.get()?;
    // SAFETY: the native device.
    let code = unsafe { (sl.set_d3d_device)(device.as_raw()) };
    if code != 0 {
        tracing::warn!("Streamline: slSetD3DDevice failed: {} ({code}); frame generation through it stays off", abi::result_name(code));
        return None;
    }
    let function = |feature: u32, name: &CStr| -> Option<*mut c_void> {
        let mut f = std::ptr::null_mut();
        // SAFETY: a NUL-terminated name and an out pointer.
        let code = unsafe { (sl.get_feature_function)(feature, name.as_ptr(), &mut f) };
        if code != 0 || f.is_null() {
            tracing::warn!("Streamline: no {} ({}, {code})", name.to_string_lossy(), abi::result_name(code));
            return None;
        }
        Some(f)
    };
    macro_rules! f {
        ($feature:expr, $name:literal, $t:ty) => {
            // SAFETY: the function of that name has the header's signature.
            function($feature, $name).map(|f| unsafe { std::mem::transmute::<*mut c_void, $t>(f) })
        };
    }
    let functions = Functions {
        dlssg_set_options: f!(abi::FEATURE_DLSS_G, c"slDLSSGSetOptions", abi::SlDlssgSetOptions),
        dlssg_get_state: f!(abi::FEATURE_DLSS_G, c"slDLSSGGetState", abi::SlDlssgGetState),
        reflex_set_options: f!(abi::FEATURE_REFLEX, c"slReflexSetOptions", abi::SlReflexSetOptions),
        reflex_get_state: f!(abi::FEATURE_REFLEX, c"slReflexGetState", abi::SlReflexGetState),
        reflex_sleep: f!(abi::FEATURE_REFLEX, c"slReflexSleep", abi::SlReflexSleep),
        pcl_set_marker: f!(abi::FEATURE_PCL, c"slPCLSetMarker", abi::SlPclSetMarker),
    };
    log_version(sl, abi::FEATURE_DLSS_G, "DLSS Frame Generation");
    log_version(sl, abi::FEATURE_REFLEX, "Reflex");
    let reflex = functions.reflex_set_options.is_some() && functions.reflex_sleep.is_some() && functions.pcl_set_marker.is_some();
    let have = reflex && functions.dlssg_set_options.is_some() && functions.dlssg_get_state.is_some();
    let _ = FUNCTIONS.set(functions);
    REFLEX_READY.store(reflex, Release);
    let queue = if have { proxied_queue(sl, device) } else { None };
    FG_READY.store(queue.is_some(), Release);
    if queue.is_none() {
        tracing::warn!("Streamline: DLSS Frame Generation stays off: the device hand-over did not complete");
    }
    queue
}

fn proxied_queue(sl: &Sl, device: &ID3D12Device) -> Option<ID3D12CommandQueue> {
    let mut raw = device.as_raw();
    // SAFETY: an owned reference of ours; on success `raw` is a new proxy
    // that holds its own reference to the device.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == device.as_raw() {
        tracing::warn!("Streamline: the device was not upgraded: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: the proxy's one reference, now ours.
    let proxy_device = unsafe { ID3D12Device::from_raw(raw) };
    let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
    // SAFETY: plain queue creation through the proxy.
    let proxy_queue: ID3D12CommandQueue = match unsafe { proxy_device.CreateCommandQueue(&desc) } {
        Ok(q) => q,
        Err(e) => {
            tracing::warn!(error = %e, "Streamline: no queue from the device proxy");
            return None;
        }
    };
    let mut native = std::ptr::null_mut();
    // SAFETY: a proxy queue; the native one comes back with a reference.
    let code = unsafe { (sl.get_native_interface)(proxy_queue.as_raw(), &mut native) };
    if code != 0 || native.is_null() {
        tracing::warn!("Streamline: no native queue behind the proxy: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: the reference slGetNativeInterface added.
    let native = unsafe { ID3D12CommandQueue::from_raw(native) };
    tracing::info!("Streamline: the direct queue was made through the device proxy (frame generation)");
    let _ = PROXIES.set(Proxies { _device: proxy_device, queue: proxy_queue });
    Some(native)
}

/// Streamline's proxy of `factory` and its proxy of the direct queue, for
/// the swap chain; `None` where frame generation through it is not ready.
pub(crate) fn swap_chain_factory(factory: &IDXGIFactory2) -> Option<(IDXGIFactory2, ID3D12CommandQueue)> {
    if !FG_READY.load(Acquire) {
        return None;
    }
    let sl = SL.get()?;
    let queue = PROXIES.get()?.queue.clone();
    let mut raw = factory.as_raw();
    // SAFETY: as for the device: a new proxy with its own reference.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == factory.as_raw() {
        tracing::warn!("Streamline: the DXGI factory was not upgraded: {} ({code})", abi::result_name(code));
        FG_READY.store(false, Release);
        return None;
    }
    // SAFETY: the proxy's reference, now ours.
    Some((unsafe { IDXGIFactory2::from_raw(raw) }, queue))
}

pub(crate) fn swap_chain_made(proxied: bool, error: Option<&windows::core::Error>) {
    SWAP_CHAIN_PROXIED.store(proxied, Release);
    if proxied {
        tracing::info!(buffers = buffers(), "Streamline: our swap chain is Streamline's proxy; DLSS Frame Generation runs on its presents");
    } else {
        FG_READY.store(false, Release);
        tracing::warn!(
            error = error.map(|e| e.to_string()).unwrap_or_default(),
            "Streamline: the swap chain could not be made through the proxy; made as before, frame generation off"
        );
    }
}

fn frame_token(sl: &Sl, index: u32) -> Option<*mut abi::FrameToken> {
    let mut token = std::ptr::null_mut();
    // SAFETY: an out pointer and an index.
    let code = unsafe { (sl.get_new_frame_token)(&mut token, &index) };
    (code == 0 && !token.is_null()).then_some(token)
}

/// Frame numbers given to Streamline are 32-bit and never 0.
fn index(frame: u64) -> u32 {
    (frame as u32).max(1)
}

// Reflex through Streamline, for `crate::reflex` (same frame numbers, same
// marker kinds: SL's PCL markers are NVAPI's).

/// `slReflexSetOptions`: 0 off, 1 low latency, 2 with boost. The SL result.
pub(crate) fn reflex_set(mode: u32, frame_limit_us: u32) -> i32 {
    let Some(set) = FUNCTIONS.get().and_then(|f| f.reflex_set_options) else { return -1 };
    let options = abi::ReflexOptions {
        base: abi::BaseStructure::new(abi::REFLEX_OPTIONS, 1),
        mode,
        frame_limit_us,
        use_markers_to_optimize: false,
        virtual_key: 0,
        id_thread: 0,
    };
    // SAFETY: filled options.
    unsafe { set(&options) }
}

/// `slReflexSleep` for frame `frame`.
pub(crate) fn reflex_sleep(frame: u64) -> i32 {
    let (Some(sl), Some(sleep)) = (SL.get(), FUNCTIONS.get().and_then(|f| f.reflex_sleep)) else { return -1 };
    let Some(token) = frame_token(sl, index(frame)) else { return -1 };
    // SAFETY: a live frame token.
    unsafe { sleep(token) }
}

/// `slPCLSetMarker` of `kind` (NVAPI's numbering) for frame `frame`.
pub(crate) fn pcl_marker(frame: u64, kind: u32) -> i32 {
    let (Some(sl), Some(marker)) = (SL.get(), FUNCTIONS.get().and_then(|f| f.pcl_set_marker)) else { return -1 };
    let Some(token) = frame_token(sl, index(frame)) else { return -1 };
    // SAFETY: a live frame token.
    unsafe { marker(kind, token) }
}

// Frame generation at the present.

#[derive(Default)]
struct State {
    /// Frame generation on, and the frames generated to each it was asked.
    on: bool,
    generated: u32,
    /// The most the card generates, as DLSS-G said (0 not asked yet).
    most: u32,
    /// The input copies tagged last: kept until a later present.
    kept: Vec<Box<dyn std::any::Any + Send>>,
    parallel_pending: Option<Box<dyn std::any::Any + Send>>,
    parallel_retained: Vec<RetainedInputs>,
}

/// Bounded pool for the separate scene and UI coverage outputs. A lease is
/// held by the command list and by the SDK's input-completion fence.
pub(crate) struct ParallelTargets {
    pub(crate) hudless: ID3D12Resource,
    pub(crate) alpha: ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    last_used_ms: AtomicU64,
    composer: Mutex<Option<crate::planes::Composer>>,
}

static PARALLEL_TARGETS: Mutex<Vec<std::sync::Arc<ParallelTargets>>> = Mutex::new(Vec::new());

pub(crate) fn sweep_parallel_targets(now: u64) {
    let Ok(mut pool) = PARALLEL_TARGETS.try_lock() else { return };
    pool.retain(|t| std::sync::Arc::strong_count(t) > 1
        || now.saturating_sub(t.last_used_ms.load(Relaxed)) < 30_000);
}

impl ParallelTargets {
    /// A separately captured scene may need the same crop and color conversion
    /// as the final picture. Its composer belongs to this exclusive lease.
    pub(crate) fn record_scene(
        &self, host: &crate::host::Host, list: &ID3D12GraphicsCommandList,
        output_space: DXGI_COLOR_SPACE_TYPE, scene: crate::planes::Plane<'_>,
    ) -> bool {
        let mut composer = self.composer.lock().unwrap_or_else(|e| e.into_inner());
        if composer.is_none() {
            *composer = crate::planes::Composer::new(&host.device).ok();
        }
        let Some(composer) = composer.as_mut() else { return false };
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(&self.hudless,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
        }
        let recorded = composer.record(host, list, &self.hudless, self.size, self.format, output_space, scene, &[]);
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(&self.hudless,
                D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
        }
        recorded
    }
}

pub(crate) fn parallel_targets(size: [u32; 2], format: DXGI_FORMAT) -> Option<std::sync::Arc<ParallelTargets>> {
    use std::sync::Arc;
    let mut pool = PARALLEL_TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    let now = crate::host::now_ms();
    pool.retain(|t| Arc::strong_count(t) > 1 || (t.size == size && t.format == format));
    if let Some(t) = pool.iter().find(|t| Arc::strong_count(t) == 1 && t.size == size && t.format == format) {
        t.last_used_ms.store(now, Relaxed);
        return Some(t.clone());
    }
    if pool.len() >= 4 { return None; }
    let make = |format| crate::dlssfg::texture(&D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]), Height: size[1], DepthOrArraySize: 1, MipLevels: 1,
        Format: format, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default()
    }, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    let t = Arc::new(ParallelTargets { hudless: make(format)?, alpha: make(DXGI_FORMAT_R8_UNORM)?, size, format,
        last_used_ms: AtomicU64::new(now), composer: Mutex::new(None) });
    pool.push(t.clone());
    Some(t)
}

struct RetainedInputs {
    fence: ID3D12Fence,
    value: u64,
    _resources: Box<dyn std::any::Any + Send>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static FG_PER: AtomicU32 = AtomicU32::new(1);
static FG_STATUS: AtomicU32 = AtomicU32::new(0);
static TAGGED: AtomicU64 = AtomicU64::new(0);
static UNTAGGED: AtomicU64 = AtomicU64::new(0);
static SHOWN: AtomicU64 = AtomicU64::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);
static PRESENT_US: AtomicU64 = AtomicU64::new(0);
static PRESENT_MAX_US: AtomicU64 = AtomicU64::new(0);
static SDK_INPUT_FENCES: AtomicU64 = AtomicU64::new(0);
static FALLBACK_INPUT_FENCES: AtomicU64 = AtomicU64::new(0);
static LAST_REFLEX_REPORT: AtomicU64 = AtomicU64::new(0);

/// Before the present of frame `frame` (its Reflex number) of a picture of
/// `size` (the back buffer's): the frame's constants and tags, and frame
/// generation switched as the layer's setting asks. Call only on a swap
/// chain that is Streamline's ([`live`]).
pub(crate) fn before_present(frame: u64, size: [u32; 2], parallel_inputs: Option<crate::dlssfg::ForStreamline>, targets: Option<std::sync::Arc<ParallelTargets>>, targets_have_alpha: bool, capture: Option<crate::hudless::Capture>) {
    if !live() {
        return;
    }
    let (Some(sl), Some(functions)) = (SL.get(), FUNCTIONS.get()) else { return };
    PRESENTS.fetch_add(1, Relaxed);
    let wanted = crate::dlssfg::asked_count();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_with(State::default);
    let parallel = crate::dlssfg::parallel_asked();
    if parallel {
        state.parallel_retained.retain(|input| unsafe { input.fence.GetCompletedValue() } < input.value);
    }
    if frame == 0 {
        // Reflex is not active: no frame number, no markers, no generation.
        if wanted != 0 {
            once!(warn, "Streamline: a present without a Reflex frame number (Reflex refused?): frame generation needs Reflex");
        }
        if parallel { crate::dlssfg::reset_streamline_history(); }
        switch(functions, state, false, wanted, size);
        return;
    }
    let Some(token) = frame_token(sl, index(frame)) else {
        once!(warn, frame, "Streamline: no frame token");
        if parallel {
            crate::dlssfg::reset_streamline_history();
            switch(functions, state, false, wanted, size);
        }
        return;
    };
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    let inputs = if parallel { parallel_inputs } else if wanted != 0 { crate::dlssfg::for_streamline() } else { None };
    let tagged = match &inputs {
        Some(f) => {
            let constants = f.constants();
            // SAFETY: constants for this frame and viewport.
            let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
            let constants_ok = code == 0;
            if code != 0 {
                once!(warn, "Streamline: slSetConstants: {} ({code})", abi::result_name(code));
            }
            let mut depth = abi::Resource::texture(f.depth.as_raw(), INPUT_STATE);
            let mut vectors = abi::Resource::texture(f.vectors.as_raw(), INPUT_STATE);
            let mut tags = vec![
                abi::ResourceTag::new(&mut depth, abi::BUFFER_DEPTH, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(f.render)),
                abi::ResourceTag::new(&mut vectors, abi::BUFFER_MOTION_VECTORS, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(f.vectors_size)),
            ];
            let mut hudless = targets.as_ref().map(|t| &t.hudless)
                .or_else(|| capture.as_ref().map(|c| &c.texture))
                .map(|t| abi::Resource::texture(t.as_raw(), INPUT_STATE));
            let mut alpha = targets.as_ref().filter(|_| targets_have_alpha)
                .map(|t| abi::Resource::texture(t.alpha.as_raw(), INPUT_STATE));
            if parallel {
                tags.push(abi::ResourceTag::new(hudless.as_mut().map_or(std::ptr::null_mut(), |r| r), abi::BUFFER_HUDLESS_COLOR, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)));
                tags.push(abi::ResourceTag::new(alpha.as_mut().map_or(std::ptr::null_mut(), |r| r), abi::BUFFER_UI_ALPHA, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)));
            }
            // SAFETY: tags of live textures of ours in their state of rest;
            // the lists that wrote them were submitted before this present.
            let code = unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, std::ptr::null_mut()) };
            if code != 0 {
                once!(warn, "Streamline: slSetTagForFrame: {} ({code})", abi::result_name(code));
            }
            once!(
                info,
                render = ?f.render,
                motion_vectors = ?f.vectors_size,
                back_buffer = ?size,
                camera = f.camera,
                near = constants.camera_near,
                far = constants.camera_far,
                fov = constants.camera_fov,
                depth_inverted = constants.depth_inverted,
                jitter = ?constants.jitter_offset,
                mvec_scale = ?constants.mvec_scale,
                "Streamline: the first frame with depth and motion vectors tagged"
            );
            code == 0 && (!parallel || constants_ok)
        }
        None => {
            if state.on {
                // No upscaling this frame (a menu, a load): what was tagged
                // may no longer hold what it did.
                let kinds = [abi::BUFFER_DEPTH, abi::BUFFER_MOTION_VECTORS, abi::BUFFER_HUDLESS_COLOR, abi::BUFFER_UI_ALPHA];
                let tags: Vec<_> = kinds[..if parallel { 4 } else { 2 }].iter().map(|&kind|
                    abi::ResourceTag::new(std::ptr::null_mut(), kind, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size))).collect();
                // SAFETY: null tags.
                unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, std::ptr::null_mut()) };
            }
            false
        }
    };
    if tagged { &TAGGED } else { &UNTAGGED }.fetch_add(1, Relaxed);
    if let Some(f) = inputs {
        if parallel {
            state.parallel_pending = Some(Box::new((f.keep, targets, capture)));
        } else {
            state.kept.push(f.keep);
            if state.kept.len() > 4 {
                state.kept.remove(0);
            }
        }
    }
    if parallel && !tagged { crate::dlssfg::reset_streamline_history(); }
    switch(functions, state, tagged, wanted, size);
}

fn switch(functions: &Functions, state: &mut State, on: bool, wanted: u32, size: [u32; 2]) {
    let Some(set_options) = functions.dlssg_set_options else { return };
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    let on = on && wanted != 0;
    if on && state.most == 0 {
        let mut options = abi::DlssgOptions::new(abi::DLSSG_ON);
        options.num_back_buffers = buffers();
        options.color_width = size[0];
        options.color_height = size[1];
        let mut s = abi::DlssgState::default();
        // SAFETY: a structure to fill, options informing the estimate.
        let code = functions.dlssg_get_state.map_or(-1, |get| unsafe { get(&viewport, &mut s, &options) });
        state.most = if code == 0 { s.num_frames_to_generate_max.max(1) } else { 1 };
        tracing::info!(most = state.most, code, "Streamline: DLSS Frame Generation: most frames generated to each on this card");
    }
    let generated = if on { wanted.min(state.most.max(1)) } else { 0 };
    if on == state.on && generated == state.generated {
        return;
    }
    let mut options = abi::DlssgOptions::new(if on { abi::DLSSG_ON } else { abi::DLSSG_OFF });
    options.num_frames_to_generate = generated.max(1);
    options.flags = abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF;
    options.num_back_buffers = buffers();
    options.color_width = size[0];
    options.color_height = size[1];
    options.on_error_callback = Some(present_error);
    // SAFETY: filled options for viewport 0, on the presenting thread.
    let code = unsafe { set_options(&viewport, &options) };
    tracing::info!(on, times = if on { generated + 1 } else { 1 }, code, result = abi::result_name(code), "Streamline: DLSS Frame Generation switched");
    if code == abi::RESULT_OK || code == abi::RESULT_WARN_OUT_OF_VRAM {
        state.on = on;
        state.generated = generated;
        if !on {
            FG_PER.store(1, Relaxed);
        }
    }
}

unsafe extern "C" fn present_error(error: *const i32) {
    // SAFETY: the error for the call.
    let code = unsafe { error.as_ref() }.copied().unwrap_or(0);
    once!(warn, hresult = format_args!("{:#x}", code as u32), "Streamline: DLSS Frame Generation: a present failed");
}

/// After the present: what DLSS-G says it showed.
pub(crate) fn after_present(swap_chain: &windows::Win32::Graphics::Dxgi::IDXGISwapChain3, success: bool, completion: Option<(ID3D12Fence, u64)>, elapsed: std::time::Duration) {
    if !live() {
        return;
    }
    let us = elapsed.as_micros().min(u64::MAX as u128) as u64;
    PRESENT_US.fetch_add(us, Relaxed);
    PRESENT_MAX_US.fetch_max(us, Relaxed);
    let get_state = FUNCTIONS.get().and_then(|f| f.dlssg_get_state);
    let (on, pending) = {
        let mut held = STATE.lock().unwrap_or_else(|e| e.into_inner());
        held.as_mut().map_or((false, None), |s| (s.on, s.parallel_pending.take()))
    };
    let mut state = abi::DlssgState::default();
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    // The SDK state and completion token describe this call, even when the
    // number of displayed frames did not advance.
    let code = if success && on {
        get_state.map_or(-1, |get| unsafe { get(&viewport, &mut state, std::ptr::null()) })
    } else { -1 };
    if let Some(resources) = pending {
        let sdk = if code == 0 && state.last_present_inputs_processing_completion_fence_value != 0 {
            unsafe { ID3D12Fence::from_raw_borrowed(&state.inputs_processing_completion_fence) }
                .map(|f| (f.clone(), state.last_present_inputs_processing_completion_fence_value))
        } else { None };
        if sdk.is_some() {
            SDK_INPUT_FENCES.fetch_add(1, Relaxed);
        } else {
            FALLBACK_INPUT_FENCES.fetch_add(1, Relaxed);
        }
        let (fence, value) = sdk.or(completion)
            .expect("parallel Streamline presentation has a completion fence");
        let mut held = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = held.as_mut() {
            s.parallel_retained.retain(|input| unsafe { input.fence.GetCompletedValue() } < input.value);
            s.parallel_retained.push(RetainedInputs { fence, value, _resources: resources });
        }
    }
    if code != 0 {
        if crate::dlssfg::parallel_asked() { crate::dlssfg::reset_streamline_history(); }
        return;
    }
    FG_PER.store(state.num_frames_actually_presented.max(1), Relaxed);
    SHOWN.fetch_add(u64::from(state.num_frames_actually_presented), Relaxed);
    let before = FG_STATUS.swap(state.status, Relaxed);
    if state.status != before {
        tracing::warn!(
            status = format_args!("{:#x}", state.status),
            "Streamline: DLSS Frame Generation status changed (0 ok, 1 output too small, 2 Reflex not seen, 4 HDR format, 8 constants invalid, 16 back buffer index not asked)"
        );
    }
    static RECOVERY: Mutex<crate::dlssfg::StreamlineRecovery> = Mutex::new(crate::dlssfg::StreamlineRecovery::new());
    if RECOVERY.lock().unwrap_or_else(|e| e.into_inner())
        .retry(swap_chain, state.num_frames_actually_presented, state.status)
    {
        tracing::info!("Streamline: generation stopped adding frames in the foreground; restarting DLSS-G");
        resizing();
    }
}

/// The host has drained the presenting queue. The SDK's input reader can
/// own a separate fence; wait for it before discarding retained resources.
pub(crate) fn drain_parallel_inputs() {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = state.as_mut() {
        for input in &s.parallel_retained {
            if unsafe { input.fence.GetCompletedValue() } < input.value {
                if let Err(error) = unsafe {
                    input.fence.SetEventOnCompletion(input.value, windows::Win32::Foundation::HANDLE::default())
                } {
                    crate::host::fail(format_args!("Streamline input fence could not be drained ({error})"));
                }
            }
        }
        s.parallel_retained.clear();
    }
}

/// Before the swap chain's buffers are made again: frame generation off
/// (asked on again at the next present).
pub(crate) fn resizing() {
    if crate::dlssfg::parallel_asked() { crate::dlssfg::reset_streamline_history(); }
    if !live() {
        return;
    }
    let Some(set_options) = FUNCTIONS.get().and_then(|f| f.dlssg_set_options) else { return };
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = state.as_mut().filter(|s| s.on) {
        let options = abi::DlssgOptions::new(abi::DLSSG_OFF);
        let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
        // SAFETY: filled options.
        unsafe { set_options(&viewport, &options) };
        s.on = false;
        s.generated = 0;
        FG_PER.store(1, Relaxed);
    }
}

/// Frames shown for each of the title's, as DLSS-G last said (1: none
/// generated).
pub fn shown_per_frame() -> u32 {
    if live() { FG_PER.load(Relaxed) } else { 1 }
}

pub(crate) fn generating() -> u32 {
    if !live() {
        return 0;
    }
    STATE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |s| s.generated)
}

/// For the layer's menu: what Streamline does, or why it does not.
pub(crate) fn most() -> u32 {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(3, |s| if s.most == 0 { 3 } else { s.most })
}

pub(crate) fn status() -> Option<String> {
    if !backend_streamline() {
        return None;
    }
    if let Some(why) = WHY_NOT.get() {
        return Some(format!("Streamline: {why}."));
    }
    if !live() {
        return Some("Streamline: not in (see the log).".to_owned());
    }
    let state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let name = if crate::dlssfg::parallel_asked() { "Parallel Streamline" } else { "DLSS-G through Streamline" };
    Some(match state.as_ref() {
        Some(s) if s.on => format!("{name}: {}x (shown {}x).", s.generated + 1, FG_PER.load(Relaxed)),
        _ => format!("{name}: off (on at the next frame with the upscaler's inputs)."),
    })
}

fn reflex_gpu_times(reports: &[abi::ReflexReport], after: u64) -> Option<(u64, usize, f64, f64)> {
    let mut completed: Vec<_> = reports.iter().filter(|report| {
        report.frame_id > after
            && report.gpu_render_start_time != 0
            && report.gpu_render_end_time > report.gpu_render_start_time
            && report.gpu_active_render_time_us != 0
            && report.gpu_frame_time_us != 0
    }).collect();
    completed.sort_unstable_by_key(|report| report.frame_id);
    completed.dedup_by_key(|report| report.frame_id);
    let latest = completed.last()?.frame_id;
    let samples = completed.len();
    let active_us: u64 = completed.iter().map(|report| u64::from(report.gpu_active_render_time_us)).sum();
    let frame_us: u64 = completed.iter().map(|report| u64::from(report.gpu_frame_time_us)).sum();
    Some((latest, samples, active_us as f64 / samples as f64 / 1e3, frame_us as f64 / samples as f64 / 1e3))
}

/// Called once by the ordinary five-second frame-rate report, including
/// release builds. Reflex's latest completed samples have their own count;
/// they need not cover every frame since the previous report.
pub(crate) fn line(frames: f64) {
    let presents = PRESENTS.swap(0, Relaxed);
    if presents == 0 {
        return;
    }
    let tagged = TAGGED.swap(0, Relaxed);
    let untagged = UNTAGGED.swap(0, Relaxed);
    let shown = SHOWN.swap(0, Relaxed);
    let present_us = PRESENT_US.swap(0, Relaxed);
    let present_max_us = PRESENT_MAX_US.swap(0, Relaxed);
    let sdk_fences = SDK_INPUT_FENCES.swap(0, Relaxed);
    let fallback_fences = FALLBACK_INPUT_FENCES.swap(0, Relaxed);
    let retained = STATE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |s| s.parallel_retained.len());
    tracing::info!(
        "  Streamline frame generation: {presents} presents ({:.2} per title frame), {tagged} tagged, {untagged} without inputs, {shown} frames shown by DLSS-G, status {:#x}; \
         Present CPU {:.2} ms on average, {:.2} ms the longest; input fences {sdk_fences} SDK, {fallback_fences} presenting-queue fallback, {retained} retained input sets",
        presents as f64 / frames.max(1.0),
        FG_STATUS.load(Relaxed),
        present_us as f64 / presents as f64 / 1e3,
        present_max_us as f64 / 1e3,
    );
    let Some(get) = FUNCTIONS.get().and_then(|functions| functions.reflex_get_state) else {
        tracing::info!("  Streamline Reflex GPU timings unavailable: slReflexGetState is unavailable");
        return;
    };
    let mut state = abi::ReflexState::default();
    // SAFETY: the SDK fills the initialized state and its report arrays.
    let code = unsafe { get(&mut state) };
    if code != 0 || !state.latency_report_available {
        tracing::info!("  Streamline Reflex GPU timings unavailable: result {code}, latency reports available {}", state.latency_report_available);
        return;
    }
    let Some((latest, samples, active_ms, frame_ms)) = reflex_gpu_times(&state.frame_report, LAST_REFLEX_REPORT.load(Relaxed)) else {
        tracing::info!("  Streamline Reflex GPU timings unavailable: no new completed reports with GPU timing data");
        return;
    };
    LAST_REFLEX_REPORT.store(latest, Relaxed);
    tracing::info!(
        "  Streamline Reflex GPU timings over {samples} new completed frame reports: GPU active render {active_ms:.2} ms/frame, GPU frame {frame_ms:.2} ms/frame (averages)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflex_gpu_times_use_only_new_complete_nonzero_reports() {
        let report = |frame_id, active_us, frame_us| abi::ReflexReport {
            frame_id,
            gpu_render_start_time: 1_000,
            gpu_render_end_time: 20_000,
            gpu_active_render_time_us: active_us,
            gpu_frame_time_us: frame_us,
            ..Default::default()
        };
        let completed = report(4, 6_000, 10_000);
        let reports = [
            completed,
            report(3, 4_000, 8_000),
            completed,
            report(2, 1_000, 2_000),
            report(5, 0, 10_000),
            report(6, 6_000, 0),
            abi::ReflexReport { gpu_render_end_time: 0, ..report(7, 6_000, 10_000) },
            abi::ReflexReport { gpu_render_start_time: 0, ..report(8, 6_000, 10_000) },
            abi::ReflexReport { gpu_render_end_time: 999, ..report(9, 6_000, 10_000) },
            report(0, 6_000, 10_000),
        ];
        assert_eq!(reflex_gpu_times(&reports, 2), Some((4, 2, 5.0, 9.0)));
        assert_eq!(reflex_gpu_times(&reports, 4), None, "old samples and unavailable fields must not look like zero GPU time");
        assert_eq!(reflex_gpu_times(&[report(5, 6_000, 10_000)], 4), Some((5, 1, 6.0, 10.0)));
        assert_eq!(reflex_gpu_times(&[], 0), None);
    }
}
