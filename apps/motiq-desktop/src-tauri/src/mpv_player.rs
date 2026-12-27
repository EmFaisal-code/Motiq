use std::ffi::{CStr, CString, c_char, c_double, c_int, c_ulong, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use libloading::Library;
use motiq_media::{MediaInfo, probe_media, resolve_ffprobe_bin};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager};

const MPV_FORMAT_STRING: c_int = 1;
const MPV_FORMAT_FLAG: c_int = 3;
const MPV_FORMAT_INT64: c_int = 4;
const MPV_FORMAT_DOUBLE: c_int = 5;

const MPV_EVENT_NONE: c_int = 0;
const MPV_EVENT_SHUTDOWN: c_int = 1;
const MPV_EVENT_END_FILE: c_int = 7;
const MPV_EVENT_FILE_LOADED: c_int = 8;
const MPV_EVENT_SEEK: c_int = 20;
const MPV_EVENT_PLAYBACK_RESTART: c_int = 21;
const MPV_EVENT_PROPERTY_CHANGE: c_int = 22;

const PROP_TIME_POS: u64 = 1;
const PROP_DURATION: u64 = 2;
const PROP_PAUSE: u64 = 3;
const PROP_SPEED: u64 = 4;
const PROP_MUTE: u64 = 5;
const PROP_EOF: u64 = 6;
const PROP_SEEKING: u64 = 7;
const PROP_HWDEC: u64 = 8;

#[repr(C)]
struct MpvEvent {
    event_id: c_int,
    error: c_int,
    reply_userdata: u64,
    data: *mut c_void,
}

#[repr(C)]
struct MpvEventProperty {
    name: *const c_char,
    format: c_int,
    data: *mut c_void,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct MpvAvailableInfo {
    pub available: bool,
    pub dll_path: Option<String>,
    pub api_version: Option<String>,
}

#[derive(Deserialize, Clone, Copy, Debug)]
#[serde(rename_all = "camelCase")]
pub struct MpvBounds {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub visible: bool,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct MpvLoadedPayload {
    pub source_path: String,
    pub source_size_bytes: u64,
    pub source_fps_float: f64,
    pub source_ext: String,
    pub media: MediaInfo,
}

#[derive(Serialize, Clone, Default)]
#[serde(rename_all = "camelCase")]
pub struct MpvStateEvent {
    pub time_pos: f64,
    pub duration: f64,
    pub paused: bool,
    pub speed: f64,
    pub muted: bool,
    pub eof: bool,
    pub seeking: bool,
    pub hwdec: String,
    pub file_loaded: bool,
}

type FnClientApiVersion = unsafe extern "C" fn() -> c_ulong;
type FnCreate = unsafe extern "C" fn() -> *mut c_void;
type FnInitialize = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnTerminateDestroy = unsafe extern "C" fn(*mut c_void);
type FnSetOption = unsafe extern "C" fn(*mut c_void, *const c_char, c_int, *mut c_void) -> c_int;
type FnSetOptionString = unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char) -> c_int;
type FnSetProperty = unsafe extern "C" fn(*mut c_void, *const c_char, c_int, *mut c_void) -> c_int;
type FnGetProperty = unsafe extern "C" fn(*mut c_void, *const c_char, c_int, *mut c_void) -> c_int;
type FnCommand = unsafe extern "C" fn(*mut c_void, *const *const c_char) -> c_int;
type FnCommandAsync = unsafe extern "C" fn(*mut c_void, u64, *const *const c_char) -> c_int;
type FnObserveProperty = unsafe extern "C" fn(*mut c_void, u64, *const c_char, c_int) -> c_int;
type FnWaitEvent = unsafe extern "C" fn(*mut c_void, c_double) -> *const MpvEvent;
type FnWakeup = unsafe extern "C" fn(*mut c_void);
type FnErrorString = unsafe extern "C" fn(c_int) -> *const c_char;

struct MpvApi {
    _lib: Library,
    client_api_version: FnClientApiVersion,
    create: FnCreate,
    initialize: FnInitialize,
    terminate_destroy: FnTerminateDestroy,
    set_option: FnSetOption,
    set_option_string: FnSetOptionString,
    set_property: FnSetProperty,
    get_property: FnGetProperty,
    command: FnCommand,
    command_async: FnCommandAsync,
    observe_property: FnObserveProperty,
    wait_event: FnWaitEvent,
    wakeup: FnWakeup,
    error_string: FnErrorString,
}

unsafe impl Send for MpvApi {}
unsafe impl Sync for MpvApi {}

impl MpvApi {
    fn load(path: &Path) -> Result<Self, String> {
        unsafe {
            let lib = Library::new(path)
                .map_err(|e| format!("failed to load {}: {e}", path.display()))?;
            let client_api_version = *lib
                .get::<FnClientApiVersion>(b"mpv_client_api_version\0")
                .map_err(|e| format!("missing mpv_client_api_version: {e}"))?;
            let create = *lib
                .get::<FnCreate>(b"mpv_create\0")
                .map_err(|e| format!("missing mpv_create: {e}"))?;
            let initialize = *lib
                .get::<FnInitialize>(b"mpv_initialize\0")
                .map_err(|e| format!("missing mpv_initialize: {e}"))?;
            let terminate_destroy = *lib
                .get::<FnTerminateDestroy>(b"mpv_terminate_destroy\0")
                .map_err(|e| format!("missing mpv_terminate_destroy: {e}"))?;
            let set_option = *lib
                .get::<FnSetOption>(b"mpv_set_option\0")
                .map_err(|e| format!("missing mpv_set_option: {e}"))?;
            let set_option_string = *lib
                .get::<FnSetOptionString>(b"mpv_set_option_string\0")
                .map_err(|e| format!("missing mpv_set_option_string: {e}"))?;
            let set_property = *lib
                .get::<FnSetProperty>(b"mpv_set_property\0")
                .map_err(|e| format!("missing mpv_set_property: {e}"))?;
            let get_property = *lib
                .get::<FnGetProperty>(b"mpv_get_property\0")
                .map_err(|e| format!("missing mpv_get_property: {e}"))?;
            let command = *lib
                .get::<FnCommand>(b"mpv_command\0")
                .map_err(|e| format!("missing mpv_command: {e}"))?;
            let command_async = *lib
                .get::<FnCommandAsync>(b"mpv_command_async\0")
                .map_err(|e| format!("missing mpv_command_async: {e}"))?;
            let observe_property = *lib
                .get::<FnObserveProperty>(b"mpv_observe_property\0")
                .map_err(|e| format!("missing mpv_observe_property: {e}"))?;
            let wait_event = *lib
                .get::<FnWaitEvent>(b"mpv_wait_event\0")
                .map_err(|e| format!("missing mpv_wait_event: {e}"))?;
            let wakeup = *lib
                .get::<FnWakeup>(b"mpv_wakeup\0")
                .map_err(|e| format!("missing mpv_wakeup: {e}"))?;
            let error_string = *lib
                .get::<FnErrorString>(b"mpv_error_string\0")
                .map_err(|e| format!("missing mpv_error_string: {e}"))?;
            Ok(Self {
                _lib: lib,
                client_api_version,
                create,
                initialize,
                terminate_destroy,
                set_option,
                set_option_string,
                set_property,
                get_property,
                command,
                command_async,
                observe_property,
                wait_event,
                wakeup,
                error_string,
            })
        }
    }

    fn err_text(&self, code: c_int) -> String {
        unsafe {
            let ptr = (self.error_string)(code);
            if ptr.is_null() {
                format!("mpv error {code}")
            } else {
                CStr::from_ptr(ptr).to_string_lossy().to_string()
            }
        }
    }
}

pub fn find_libmpv_dll(workspace_root: &Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("runtime").join("libmpv-2.dll"));
            candidates.push(dir.join("libmpv-2.dll"));
        }
    }
    candidates.push(workspace_root.join("runtime").join("libmpv-2.dll"));
    candidates.push(
        workspace_root
            .join("dist")
            .join(format!("Motiq-v{}-win64", env!("CARGO_PKG_VERSION")))
            .join("runtime")
            .join("libmpv-2.dll"),
    );
    if let Ok(entries) = std::fs::read_dir(workspace_root.join("dist")) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let candidate = p.join("runtime").join("libmpv-2.dll");
                if candidate.is_file() {
                    candidates.push(candidate);
                }
            }
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

static MPV_API_CACHE: OnceLock<Result<(PathBuf, Arc<MpvApi>, String), String>> = OnceLock::new();

fn load_mpv_api(workspace_root: &Path) -> Result<(PathBuf, Arc<MpvApi>, String), String> {
    let res = MPV_API_CACHE.get_or_init(|| {
        let Some(dll_path) = find_libmpv_dll(workspace_root) else {
            return Err("libmpv-2.dll not found in runtime/".to_string());
        };
        let api = MpvApi::load(&dll_path)?;
        let raw = unsafe { (api.client_api_version)() };
        let ver = format!("{}.{}", raw >> 16, raw & 0xffff);
        Ok((dll_path, Arc::new(api), ver))
    });
    res.clone()
}

pub fn probe_mpv_available(workspace_root: &Path) -> MpvAvailableInfo {
    match load_mpv_api(workspace_root) {
        Ok((path, _, ver)) => MpvAvailableInfo {
            available: true,
            dll_path: Some(path.to_string_lossy().to_string()),
            api_version: Some(ver),
        },
        Err(_) => MpvAvailableInfo {
            available: false,
            dll_path: None,
            api_version: None,
        },
    }
}

#[cfg(windows)]
mod win_child {
    use std::ffi::c_void;
    use std::sync::Once;
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::{BLACK_BRUSH, GetStockObject};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CS_HREDRAW, CS_VREDRAW, CreateWindowExW, DefWindowProcW, DestroyWindow, HTTRANSPARENT,
        HWND_TOP, RegisterClassW, SWP_HIDEWINDOW, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
        SWP_SHOWWINDOW, SetWindowPos, WM_NCHITTEST, WNDCLASSW, WS_CHILD, WS_CLIPSIBLINGS,
        WS_EX_NOACTIVATE,
    };

    static CLASS_REG: Once = Once::new();
    const CLASS_NAME: &[u16] = &[
        b'M' as u16, b'o' as u16, b't' as u16, b'i' as u16, b'q' as u16, b'M' as u16, b'p' as u16,
        b'v' as u16, b'H' as u16, b'o' as u16, b's' as u16, b't' as u16, 0,
    ];

    unsafe extern "system" fn mpv_host_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        // Returning HTTRANSPARENT passes all mouse clicks, drag-and-drop, and hit-testing
        // straight through to WebView2 underneath so keyboard shortcuts & UI never lose focus.
        if msg == WM_NCHITTEST {
            return HTTRANSPARENT as LRESULT;
        }
        unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
    }

    pub fn create_child_hwnd(parent_hwnd: isize) -> Result<isize, String> {
        unsafe {
            let hinst = GetModuleHandleW(std::ptr::null());
            CLASS_REG.call_once(|| {
                let wc = WNDCLASSW {
                    style: CS_HREDRAW | CS_VREDRAW,
                    lpfnWndProc: Some(mpv_host_wnd_proc),
                    cbClsExtra: 0,
                    cbWndExtra: 0,
                    hInstance: hinst,
                    hIcon: std::ptr::null_mut(),
                    hCursor: std::ptr::null_mut(),
                    hbrBackground: GetStockObject(BLACK_BRUSH),
                    lpszMenuName: std::ptr::null(),
                    lpszClassName: CLASS_NAME.as_ptr(),
                };
                RegisterClassW(&wc);
            });

            let hwnd = CreateWindowExW(
                WS_EX_NOACTIVATE,
                CLASS_NAME.as_ptr(),
                std::ptr::null(),
                WS_CHILD | WS_CLIPSIBLINGS,
                0,
                0,
                1,
                1,
                parent_hwnd as *mut c_void,
                std::ptr::null_mut(),
                hinst,
                std::ptr::null(),
            );
            if hwnd.is_null() {
                return Err("CreateWindowExW failed for libmpv host HWND".to_string());
            }
            Ok(hwnd as isize)
        }
    }

    pub fn apply_bounds(hwnd: isize, x: i32, y: i32, w: i32, h: i32, visible: bool) {
        if hwnd == 0 {
            return;
        }
        unsafe {
            if visible && w > 2 && h > 2 {
                SetWindowPos(
                    hwnd as *mut c_void,
                    HWND_TOP,
                    x,
                    y,
                    w,
                    h,
                    SWP_NOACTIVATE | SWP_SHOWWINDOW,
                );
            } else {
                SetWindowPos(
                    hwnd as *mut c_void,
                    HWND_TOP,
                    0,
                    0,
                    0,
                    0,
                    SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE | SWP_HIDEWINDOW,
                );
            }
        }
    }

    pub fn raise_to_top(hwnd: isize) {
        if hwnd != 0 {
            unsafe {
                SetWindowPos(
                    hwnd as *mut c_void,
                    HWND_TOP,
                    0,
                    0,
                    0,
                    0,
                    SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE,
                );
            }
        }
    }

    pub fn destroy_hwnd(hwnd: isize) {
        if hwnd != 0 {
            unsafe {
                DestroyWindow(hwnd as *mut c_void);
            }
        }
    }
}

struct MpvRuntime {
    api: Arc<MpvApi>,
    ctx: usize, // *mut c_void stored as usize for Send
    child_hwnd: isize,
    stop_flag: Arc<AtomicBool>,
    user_wants_playing: Arc<AtomicBool>,
    is_seeking: Arc<AtomicBool>,
    live_state: Arc<Mutex<MpvStateEvent>>,
    event_thread: Option<thread::JoinHandle<()>>,
}

static MPV_INSTANCE: OnceLock<Mutex<Option<MpvRuntime>>> = OnceLock::new();

fn instance_lock() -> &'static Mutex<Option<MpvRuntime>> {
    MPV_INSTANCE.get_or_init(|| Mutex::new(None))
}

fn mpv_set_opt_str(api: &MpvApi, ctx: *mut c_void, key: &str, val: &str) -> Result<(), String> {
    let k = CString::new(key).map_err(|e| e.to_string())?;
    let v = CString::new(val).map_err(|e| e.to_string())?;
    let rc = unsafe { (api.set_option_string)(ctx, k.as_ptr(), v.as_ptr()) };
    if rc < 0 {
        return Err(format!("mpv option {key}={val}: {}", api.err_text(rc)));
    }
    Ok(())
}

fn mpv_cmd_sync(api: &MpvApi, ctx: *mut c_void, args: &[&str]) -> Result<(), String> {
    let cstrings: Vec<CString> = args
        .iter()
        .map(|s| CString::new(*s).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let mut ptrs: Vec<*const c_char> = cstrings.iter().map(|s| s.as_ptr()).collect();
    ptrs.push(std::ptr::null());
    let rc = unsafe { (api.command)(ctx, ptrs.as_ptr()) };
    if rc < 0 {
        return Err(format!(
            "mpv command {:?} failed: {}",
            args.first().copied().unwrap_or(""),
            api.err_text(rc)
        ));
    }
    Ok(())
}

fn mpv_cmd_async(api: &MpvApi, ctx: *mut c_void, args: &[&str]) -> Result<(), String> {
    let cstrings: Vec<CString> = args
        .iter()
        .map(|s| CString::new(*s).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let mut ptrs: Vec<*const c_char> = cstrings.iter().map(|s| s.as_ptr()).collect();
    ptrs.push(std::ptr::null());
    let rc = unsafe { (api.command_async)(ctx, 0, ptrs.as_ptr()) };
    if rc < 0 {
        return Err(format!(
            "mpv async command {:?} failed: {}",
            args.first().copied().unwrap_or(""),
            api.err_text(rc)
        ));
    }
    Ok(())
}

fn mpv_set_flag(api: &MpvApi, ctx: *mut c_void, name: &str, value: bool) -> Result<(), String> {
    let k = CString::new(name).map_err(|e| e.to_string())?;
    let mut flag: c_int = if value { 1 } else { 0 };
    let rc = unsafe {
        (api.set_property)(
            ctx,
            k.as_ptr(),
            MPV_FORMAT_FLAG,
            (&mut flag as *mut c_int).cast(),
        )
    };
    if rc < 0 {
        return Err(format!("mpv set {name}: {}", api.err_text(rc)));
    }
    Ok(())
}

fn mpv_set_double(api: &MpvApi, ctx: *mut c_void, name: &str, value: f64) -> Result<(), String> {
    let k = CString::new(name).map_err(|e| e.to_string())?;
    let mut val: c_double = value;
    let rc = unsafe {
        (api.set_property)(
            ctx,
            k.as_ptr(),
            MPV_FORMAT_DOUBLE,
            (&mut val as *mut c_double).cast(),
        )
    };
    if rc < 0 {
        return Err(format!("mpv set {name}: {}", api.err_text(rc)));
    }
    Ok(())
}

fn mpv_get_flag(api: &MpvApi, ctx: *mut c_void, name: &str) -> bool {
    let Ok(k) = CString::new(name) else {
        return false;
    };
    let mut flag: c_int = 0;
    let rc = unsafe {
        (api.get_property)(
            ctx,
            k.as_ptr(),
            MPV_FORMAT_FLAG,
            (&mut flag as *mut c_int).cast(),
        )
    };
    rc >= 0 && flag != 0
}

fn ensure_mpv_initialized(app: &AppHandle, workspace_root: &Path) -> Result<(), String> {
    let mut guard = instance_lock()
        .lock()
        .map_err(|_| "mpv lock poisoned".to_string())?;
    if guard.is_some() {
        return Ok(());
    }

    #[cfg(not(windows))]
    {
        let _ = (app, workspace_root);
        return Err("Native libmpv viewport is currently Windows-only.".to_string());
    }

    #[cfg(windows)]
    {
        let (_, api, _) = load_mpv_api(workspace_root)?;
        let main_win = app
            .get_webview_window("main")
            .ok_or_else(|| "main window not found".to_string())?;
        let parent_hwnd = main_win
            .hwnd()
            .map_err(|e| format!("failed to read main HWND: {e}"))?
            .0 as isize;

        let (tx, rx) = mpsc::channel::<Result<isize, String>>();
        app.run_on_main_thread(move || {
            let _ = tx.send(win_child::create_child_hwnd(parent_hwnd));
        })
        .map_err(|e| format!("failed to schedule HWND creation on UI thread: {e}"))?;
        let child_hwnd = rx
            .recv_timeout(Duration::from_secs(5))
            .map_err(|_| "timed out creating libmpv viewport HWND".to_string())??;

        let ctx = unsafe { (api.create)() };
        if ctx.is_null() {
            win_child::destroy_hwnd(child_hwnd);
            return Err("mpv_create returned null".to_string());
        }

        // Bind libmpv D3D11 GPU rendering into our child HWND.
        let mut wid_val: i64 = child_hwnd as i64;
        let wid_key = CString::new("wid").unwrap();
        let rc_wid = unsafe {
            (api.set_option)(
                ctx,
                wid_key.as_ptr(),
                MPV_FORMAT_INT64,
                (&mut wid_val as *mut i64).cast(),
            )
        };
        if rc_wid < 0 {
            unsafe { (api.terminate_destroy)(ctx) };
            win_child::destroy_hwnd(child_hwnd);
            return Err(format!("mpv set wid failed: {}", api.err_text(rc_wid)));
        }

        let options = [
            ("vo", "gpu"),
            ("gpu-api", "d3d11"),
            ("hwdec", "d3d11va,dxva2,auto-safe"),
            ("vd-lavc-fast", "yes"),
            ("vd-lavc-threads", "0"),
            ("keep-open", "yes"),
            ("pause", "yes"),
            ("mute", "yes"),
            ("osc", "no"),
            ("osd-level", "0"),
            ("input-default-bindings", "no"),
            ("input-vo-keyboard", "no"),
            ("input-cursor", "no"),
            ("hr-seek", "yes"),
            ("hr-seek-framedrop", "yes"),
            ("cache", "yes"),
            ("demuxer-max-bytes", "200MiB"),
            ("demuxer-max-back-bytes", "150MiB"),
            ("video-sync", "audio"),
            ("idle", "yes"),
            ("background-color", "#0e1116"),
        ];
        for (k, v) in options {
            let _ = mpv_set_opt_str(&api, ctx, k, v);
        }

        let init_rc = unsafe { (api.initialize)(ctx) };
        if init_rc < 0 {
            unsafe { (api.terminate_destroy)(ctx) };
            win_child::destroy_hwnd(child_hwnd);
            return Err(format!("mpv_initialize failed: {}", api.err_text(init_rc)));
        }

        unsafe {
            let obs: &[(u64, &str, c_int)] = &[
                (PROP_TIME_POS, "time-pos", MPV_FORMAT_DOUBLE),
                (PROP_DURATION, "duration", MPV_FORMAT_DOUBLE),
                (PROP_PAUSE, "pause", MPV_FORMAT_FLAG),
                (PROP_SPEED, "speed", MPV_FORMAT_DOUBLE),
                (PROP_MUTE, "mute", MPV_FORMAT_FLAG),
                (PROP_EOF, "eof-reached", MPV_FORMAT_FLAG),
                (PROP_SEEKING, "seeking", MPV_FORMAT_FLAG),
                (PROP_HWDEC, "hwdec-current", MPV_FORMAT_STRING),
            ];
            for &(id, name, fmt) in obs {
                if let Ok(c) = CString::new(name) {
                    (api.observe_property)(ctx, id, c.as_ptr(), fmt);
                }
            }
        }

        let stop_flag = Arc::new(AtomicBool::new(false));
        let user_wants_playing = Arc::new(AtomicBool::new(false));
        let is_seeking = Arc::new(AtomicBool::new(false));
        let live_state = Arc::new(Mutex::new(MpvStateEvent {
            paused: true,
            muted: true,
            speed: 1.0,
            ..Default::default()
        }));

        let api_ev = Arc::clone(&api);
        let ctx_addr = ctx as usize;
        let stop_ev = Arc::clone(&stop_flag);
        let wants_play_ev = Arc::clone(&user_wants_playing);
        let seeking_ev = Arc::clone(&is_seeking);
        let state_ev = Arc::clone(&live_state);
        let app_ev = app.clone();

        let event_thread = thread::Builder::new()
            .name("motiq-mpv-events".to_string())
            .spawn(move || {
                let mut last_emit = Instant::now() - Duration::from_secs(1);
                let mut dirty = false;
                let mut raw_mpv_paused = true;

                while !stop_ev.load(Ordering::Acquire) {
                    let ev_ptr = unsafe { (api_ev.wait_event)(ctx_addr as *mut c_void, 0.04) };
                    if ev_ptr.is_null() {
                        continue;
                    }
                    let ev = unsafe { &*ev_ptr };
                    let mut force_emit = false;

                    match ev.event_id {
                        MPV_EVENT_SHUTDOWN => break,
                        MPV_EVENT_NONE => {}
                        MPV_EVENT_FILE_LOADED => {
                            seeking_ev.store(false, Ordering::Release);
                            if let Ok(mut st) = state_ev.lock() {
                                st.file_loaded = true;
                                st.eof = false;
                                st.seeking = false;
                            }
                            force_emit = true;
                        }
                        MPV_EVENT_END_FILE => {
                            wants_play_ev.store(false, Ordering::Release);
                            seeking_ev.store(false, Ordering::Release);
                            if let Ok(mut st) = state_ev.lock() {
                                st.seeking = false;
                                st.paused = true;
                            }
                            force_emit = true;
                        }
                        MPV_EVENT_SEEK => {
                            seeking_ev.store(true, Ordering::Release);
                            if let Ok(mut st) = state_ev.lock() {
                                st.seeking = true;
                            }
                            force_emit = true;
                        }
                        MPV_EVENT_PLAYBACK_RESTART => {
                            seeking_ev.store(false, Ordering::Release);
                            if let Ok(mut st) = state_ev.lock() {
                                st.seeking = false;
                            }
                            force_emit = true;
                        }
                        MPV_EVENT_PROPERTY_CHANGE => {
                            if !ev.data.is_null() {
                                let prop = unsafe { &*(ev.data as *const MpvEventProperty) };
                                if let Ok(mut st) = state_ev.lock() {
                                    match ev.reply_userdata {
                                        PROP_TIME_POS
                                            if prop.format == MPV_FORMAT_DOUBLE
                                                && !prop.data.is_null() =>
                                        {
                                            let v = unsafe { *(prop.data as *const c_double) };
                                            if v.is_finite() && v >= 0.0 {
                                                st.time_pos = v;
                                                // Emit immediately when paused/stepping so 1-frame A/D snaps at 0ms latency.
                                                if !wants_play_ev.load(Ordering::Acquire) {
                                                    force_emit = true;
                                                } else {
                                                    dirty = true;
                                                }
                                            }
                                        }
                                        PROP_DURATION
                                            if prop.format == MPV_FORMAT_DOUBLE
                                                && !prop.data.is_null() =>
                                        {
                                            let v = unsafe { *(prop.data as *const c_double) };
                                            if v.is_finite() && v > 0.0 {
                                                st.duration = v;
                                                force_emit = true;
                                            }
                                        }
                                        PROP_PAUSE
                                            if prop.format == MPV_FORMAT_FLAG
                                                && !prop.data.is_null() =>
                                        {
                                            raw_mpv_paused =
                                                unsafe { *(prop.data as *const c_int) } != 0;
                                            force_emit = true;
                                        }
                                        PROP_SPEED
                                            if prop.format == MPV_FORMAT_DOUBLE
                                                && !prop.data.is_null() =>
                                        {
                                            let v = unsafe { *(prop.data as *const c_double) };
                                            if v.is_finite() && v > 0.0 {
                                                st.speed = v;
                                                force_emit = true;
                                            }
                                        }
                                        PROP_MUTE
                                            if prop.format == MPV_FORMAT_FLAG
                                                && !prop.data.is_null() =>
                                        {
                                            st.muted = unsafe { *(prop.data as *const c_int) } != 0;
                                            force_emit = true;
                                        }
                                        PROP_EOF
                                            if prop.format == MPV_FORMAT_FLAG
                                                && !prop.data.is_null() =>
                                        {
                                            let reached =
                                                unsafe { *(prop.data as *const c_int) } != 0;
                                            st.eof = reached;
                                            if reached {
                                                wants_play_ev.store(false, Ordering::Release);
                                            }
                                            force_emit = true;
                                        }
                                        PROP_SEEKING
                                            if prop.format == MPV_FORMAT_FLAG
                                                && !prop.data.is_null() =>
                                        {
                                            let is_s =
                                                unsafe { *(prop.data as *const c_int) } != 0;
                                            seeking_ev.store(is_s, Ordering::Release);
                                            st.seeking = is_s;
                                            force_emit = true;
                                        }
                                        PROP_HWDEC
                                            if prop.format == MPV_FORMAT_STRING
                                                && !prop.data.is_null() =>
                                        {
                                            let cstr_ptr =
                                                unsafe { *(prop.data as *const *const c_char) };
                                            if !cstr_ptr.is_null() {
                                                st.hwdec = unsafe { CStr::from_ptr(cstr_ptr) }
                                                    .to_string_lossy()
                                                    .to_string();
                                                force_emit = true;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        _ => {}
                    }

                    if force_emit || (dirty && last_emit.elapsed() >= Duration::from_millis(25)) {
                        if let Ok(mut st) = state_ev.lock() {
                            // Never leak mpv's transient pause=false during frame-step or mid-seek.
                            st.paused = !wants_play_ev.load(Ordering::Acquire)
                                || raw_mpv_paused
                                || st.seeking;
                            let snapshot = st.clone();
                            drop(st);
                            let _ = app_ev.emit("motiq://mpv-state", snapshot);
                        }
                        dirty = false;
                        last_emit = Instant::now();
                    }
                }
            })
            .map_err(|e| format!("failed to spawn mpv event thread: {e}"))?;

        *guard = Some(MpvRuntime {
            api,
            ctx: ctx_addr,
            child_hwnd,
            stop_flag,
            user_wants_playing,
            is_seeking,
            live_state,
            event_thread: Some(event_thread),
        });
        Ok(())
    }
}

pub fn set_bounds(app: &AppHandle, bounds: MpvBounds) -> Result<(), String> {
    let hwnd = {
        let guard = instance_lock()
            .lock()
            .map_err(|_| "mpv lock poisoned".to_string())?;
        guard.as_ref().map(|r| r.child_hwnd).unwrap_or(0)
    };
    #[cfg(windows)]
    if hwnd != 0 {
        let _ = app.run_on_main_thread(move || {
            win_child::apply_bounds(
                hwnd,
                bounds.x,
                bounds.y,
                bounds.width,
                bounds.height,
                bounds.visible,
            );
        });
    }
    #[cfg(not(windows))]
    {
        let _ = (app, bounds, hwnd);
    }
    Ok(())
}

pub fn load_file(
    app: &AppHandle,
    workspace_root: &Path,
    source_path: &str,
    bounds: MpvBounds,
    muted: bool,
) -> Result<MpvLoadedPayload, String> {
    let src = PathBuf::from(source_path);
    if !src.is_file() {
        return Err(format!("Source video not found: {}", src.display()));
    }
    let source_size_bytes = std::fs::metadata(&src).map(|m| m.len()).unwrap_or(0);
    let media = probe_media(&resolve_ffprobe_bin(), &src).map_err(|e| e.to_string())?;
    let source_fps_float = media.r_frame_rate.as_f64();
    let source_ext = src
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "mp4".to_string());

    ensure_mpv_initialized(app, workspace_root)?;

    {
        let guard = instance_lock()
            .lock()
            .map_err(|_| "mpv lock poisoned".to_string())?;
        let rt = guard
            .as_ref()
            .ok_or_else(|| "mpv failed to initialize".to_string())?;
        let ctx = rt.ctx as *mut c_void;
        rt.user_wants_playing.store(false, Ordering::Release);
        rt.is_seeking.store(false, Ordering::Release);
        if let Ok(mut st) = rt.live_state.lock() {
            st.time_pos = 0.0;
            st.duration = media.duration_sec.unwrap_or(0.0);
            st.paused = true;
            st.speed = 1.0;
            st.muted = muted;
            st.eof = false;
            st.seeking = false;
            st.file_loaded = false;
        }
        let _ = mpv_set_flag(&rt.api, ctx, "pause", true);
        let _ = mpv_set_flag(&rt.api, ctx, "mute", muted);
        let _ = mpv_set_double(&rt.api, ctx, "speed", 1.0);
        mpv_cmd_sync(&rt.api, ctx, &["loadfile", source_path, "replace"])?;
    }

    set_bounds(app, bounds)?;

    Ok(MpvLoadedPayload {
        source_path: src.to_string_lossy().to_string(),
        source_size_bytes,
        source_fps_float,
        source_ext,
        media,
    })
}

pub fn run_command(
    app: &AppHandle,
    action: &str,
    value: Option<f64>,
    flag: Option<bool>,
) -> Result<(), String> {
    let guard = instance_lock()
        .lock()
        .map_err(|_| "mpv lock poisoned".to_string())?;
    let Some(rt) = guard.as_ref() else {
        return Ok(());
    };
    let ctx = rt.ctx as *mut c_void;

    match action {
        "play" => {
            rt.user_wants_playing.store(true, Ordering::Release);
            if mpv_get_flag(&rt.api, ctx, "eof-reached") {
                rt.is_seeking.store(true, Ordering::Release);
                let _ = mpv_cmd_sync(&rt.api, ctx, &["seek", "0", "absolute+exact"]);
            }
            mpv_set_flag(&rt.api, ctx, "pause", false)?;
        }
        "pause" => {
            rt.user_wants_playing.store(false, Ordering::Release);
            mpv_set_flag(&rt.api, ctx, "pause", true)?;
        }
        "toggle_pause" => {
            let next_play = !rt.user_wants_playing.load(Ordering::Acquire);
            rt.user_wants_playing.store(next_play, Ordering::Release);
            if next_play && mpv_get_flag(&rt.api, ctx, "eof-reached") {
                rt.is_seeking.store(true, Ordering::Release);
                let _ = mpv_cmd_sync(&rt.api, ctx, &["seek", "0", "absolute+exact"]);
            }
            mpv_set_flag(&rt.api, ctx, "pause", !next_play)?;
            #[cfg(windows)]
            {
                let hwnd = rt.child_hwnd;
                if hwnd != 0 {
                    let _ = app.run_on_main_thread(move || {
                        win_child::raise_to_top(hwnd);
                    });
                }
            }
        }
        "seek_exact" => {
            rt.is_seeking.store(true, Ordering::Release);
            let t = value.unwrap_or(0.0).max(0.0);
            let ts = format!("{t:.6}");
            mpv_cmd_async(&rt.api, ctx, &["seek", &ts, "absolute+exact"])?;
        }
        "seek_fast" => {
            rt.is_seeking.store(true, Ordering::Release);
            let t = value.unwrap_or(0.0).max(0.0);
            let ts = format!("{t:.6}");
            mpv_cmd_async(&rt.api, ctx, &["seek", &ts, "absolute+keyframes"])?;
        }
        "seek_rel_fast" => {
            rt.is_seeking.store(true, Ordering::Release);
            let delta = value.unwrap_or(0.0);
            let ds = format!("{delta:.6}");
            mpv_cmd_async(&rt.api, ctx, &["seek", &ds, "relative+keyframes"])?;
        }
        "frame_step" => {
            rt.user_wants_playing.store(false, Ordering::Release);
            // Guard: never fire raw frame-step while mpv is mid-seek (it gets swallowed and unpauses).
            if !rt.is_seeking.load(Ordering::Acquire) {
                mpv_cmd_async(&rt.api, ctx, &["frame-step"])?;
            }
        }
        "frame_back_step" => {
            rt.user_wants_playing.store(false, Ordering::Release);
            if !rt.is_seeking.load(Ordering::Acquire) {
                mpv_cmd_async(&rt.api, ctx, &["frame-back-step"])?;
            }
        }
        "set_speed" => {
            let s = value.unwrap_or(1.0).clamp(0.1, 8.0);
            mpv_set_double(&rt.api, ctx, "speed", s)?;
        }
        "set_mute" => {
            mpv_set_flag(&rt.api, ctx, "mute", flag.unwrap_or(false))?;
        }
        "stop" => {
            rt.user_wants_playing.store(false, Ordering::Release);
            rt.is_seeking.store(false, Ordering::Release);
            let _ = mpv_cmd_sync(&rt.api, ctx, &["stop"]);
            let hwnd = rt.child_hwnd;
            #[cfg(windows)]
            if hwnd != 0 {
                let _ = app.run_on_main_thread(move || {
                    win_child::apply_bounds(hwnd, 0, 0, 0, 0, false);
                });
            }
        }
        other => return Err(format!("unknown mpv action: {other}")),
    }
    Ok(())
}

pub fn shutdown_mpv() {
    let Ok(mut guard) = instance_lock().lock() else {
        return;
    };
    let Some(mut rt) = guard.take() else {
        return;
    };
    rt.stop_flag.store(true, Ordering::Release);
    let ctx = rt.ctx as *mut c_void;
    unsafe {
        (rt.api.wakeup)(ctx);
    }
    if let Some(handle) = rt.event_thread.take() {
        let _ = handle.join();
    }
    unsafe {
        (rt.api.terminate_destroy)(ctx);
    }
    #[cfg(windows)]
    win_child::destroy_hwnd(rt.child_hwnd);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_libmpv_loads_and_reports_api_v2() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..");
        let info = probe_mpv_available(&root);
        assert!(info.available, "libmpv-2.dll should be found in runtime/");
        let ver = info.api_version.unwrap_or_default();
        assert!(ver.starts_with("2."), "expected mpv API 2.x, got {ver}");
    }
}
