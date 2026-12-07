//! Intel XeSS Super Resolution (`LARP_UPSCALER=xess` / `4`) in place of the title's FidelityFX upscaler, loaded at
//! runtime from Intel's `libxess.dll` in `LARP_XESS_PATH` (or `xess\` beside `larp.exe`).
//!
//! Each FidelityFX dispatch on an XeSS context lazily initializes (or recreates, when output size, quality tier, or
//! init flags change) an `xess_context_handle_t` on the host D3D12 device, holds `Arc<Session>` on the host command
//! list so `xessDestroyContext` only runs after GPU completion, transitions inputs to `NON_PIXEL_SHADER_RESOURCE` and
//! output to `UNORDERED_ACCESS`, calls `xessD3D12Execute`, optionally applies NIS sharpening ([`crate::sharpen`]), and
//! hands the frame's depth and motion vectors to [`crate::dlssfg::dispatched`] for frame generation.

use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use crate::ffx::{self, Header};
use crate::object::This;

type Handle = *mut c_void;
type LogFn = unsafe extern "C" fn(*const c_char, u32);

const SUCCESS: i32 = 0;

// xess_init_flags_t (XeSS SDK 3.0.2, xess.h).
const INIT_HIGH_RES_MV: u32 = 1 << 0;
const INIT_INVERTED_DEPTH: u32 = 1 << 1;
const INIT_EXPOSURE_SCALE_TEXTURE: u32 = 1 << 2;
const INIT_LDR_INPUT_COLOR: u32 = 1 << 6;
const INIT_JITTERED_MV: u32 = 1 << 7;
const INIT_ENABLE_AUTOEXPOSURE: u32 = 1 << 8;

// xess_quality_settings_t (xess.h).
const QUALITY_ULTRA_PERFORMANCE: i32 = 100;
const QUALITY_PERFORMANCE: i32 = 101;
const QUALITY_BALANCED: i32 = 102;
const QUALITY_QUALITY: i32 = 103;
const QUALITY_ULTRA_QUALITY: i32 = 104;
const QUALITY_ULTRA_QUALITY_PLUS: i32 = 105;
const QUALITY_AA: i32 = 106;

const LOG_WARNING: u32 = 2;

// FFX_UPSCALE_ENABLE_* flags from the title's FidelityFX context.
const FFX_HDR: u32 = 1 << 0;
const FFX_DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const FFX_MV_JITTERED: u32 = 1 << 2;
const FFX_DEPTH_INVERTED: u32 = 1 << 3;
const FFX_AUTO_EXPOSURE: u32 = 1 << 5;

#[repr(C)]
#[derive(Default)]
struct Version {
    major: u16,
    minor: u16,
    patch: u16,
    reserved: u16,
}

#[repr(C)]
struct InitParams {
    output_resolution: [u32; 2],
    quality_setting: i32,
    init_flags: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: *mut c_void,
    buffer_heap_offset: u64,
    temp_texture_heap: *mut c_void,
    texture_heap_offset: u64,
    pipeline_library: *mut c_void,
}

#[repr(C)]
struct ExecuteParams {
    color_texture: *mut c_void,
    velocity_texture: *mut c_void,
    depth_texture: *mut c_void,
    exposure_scale_texture: *mut c_void,
    responsive_pixel_mask_texture: *mut c_void,
    output_texture: *mut c_void,
    jitter_offset_x: f32,
    jitter_offset_y: f32,
    exposure_scale: f32,
    reset_history: u32,
    input_width: u32,
    input_height: u32,
    input_color_base: [u32; 2],
    input_motion_vector_base: [u32; 2],
    input_depth_base: [u32; 2],
    input_responsive_mask_base: [u32; 2],
    reserved0: [u32; 2],
    output_color_base: [u32; 2],
    descriptor_heap: *mut c_void,
    descriptor_heap_offset: u32,
}

const _: () = {
    assert!(size_of::<InitParams>() == 64);
    assert!(size_of::<ExecuteParams>() == 136);
    assert!(std::mem::offset_of!(ExecuteParams, jitter_offset_x) == 48);
    assert!(std::mem::offset_of!(ExecuteParams, descriptor_heap) == 120);
};

/// `ffxDispatchDescUpscale` (title's layout, matching [`crate::fsr`]).
#[repr(C)]
#[derive(Clone, Copy)]
struct DispatchUpscale {
    header: Header,
    command_list: *mut c_void,
    /// Colour, depth, motion vectors, exposure, reactive, transparency, output.
    resources: [ffx::Resource; 7],
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
    render: [u32; 2],
    upscale: [u32; 2],
    sharpen: u8,
    sharpness: f32,
    frame_ms: f32,
    pre_exposure: f32,
    reset: u8,
    planes: [f32; 2],
    fov: f32,
    meters: f32,
    flags: u32,
}

struct Api {
    create_context: unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32,
    destroy_context: unsafe extern "C" fn(Handle) -> i32,
    set_logging: unsafe extern "C" fn(Handle, u32, LogFn) -> i32,
    init: unsafe extern "C" fn(Handle, *const InitParams) -> i32,
    execute: unsafe extern "C" fn(Handle, *mut c_void, *const ExecuteParams) -> i32,
    set_velocity_scale: unsafe extern "C" fn(Handle, f32, f32) -> i32,
    set_exposure_multiplier: unsafe extern "C" fn(Handle, f32) -> i32,
}

static API: OnceLock<Result<Api, String>> = OnceLock::new();
static VERSION: OnceLock<String> = OnceLock::new();
static LINE: OnceLock<Result<String, String>> = OnceLock::new();

static CREATED: AtomicU64 = AtomicU64::new(0);
static DESTROYED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);

fn load() -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    let dir = crate::xefg::dll_dir().ok_or("LARP_XESS_PATH unset and no xess folder beside larp.exe")?;
    let path = dir.join("libxess.dll");
    let wide: Vec<u16> = path.to_string_lossy().encode_utf16().chain([0]).collect();
    // SAFETY: a terminated path.
    let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if module.is_null() {
        return Err(format!("no {}", path.display()));
    }
    let find = |name: &CStr| -> Result<usize, String> {
        // SAFETY: a loaded module and a terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as usize)
            .ok_or_else(|| format!("no {}", name.to_string_lossy()))
    };
    macro_rules! f {
        ($n:literal) => {
            // SAFETY: the SDK's export of the field's signature.
            unsafe { std::mem::transmute::<usize, _>(find($n)?) }
        };
    }
    let get_version: unsafe extern "C" fn(*mut Version) -> i32 = f!(c"xessGetVersion");
    let mut v = Version::default();
    // SAFETY: room for the answer.
    if unsafe { get_version(&mut v) } >= SUCCESS {
        let _ = VERSION.set(format!("{}.{}.{}", v.major, v.minor, v.patch));
    }
    Ok(Api {
        create_context: f!(c"xessD3D12CreateContext"),
        destroy_context: f!(c"xessDestroyContext"),
        set_logging: f!(c"xessSetLoggingCallback"),
        init: f!(c"xessD3D12Init"),
        execute: f!(c"xessD3D12Execute"),
        set_velocity_scale: f!(c"xessSetVelocityScale"),
        set_exposure_multiplier: f!(c"xessSetExposureMultiplier"),
    })
}

fn api() -> Option<&'static Api> {
    API.get_or_init(load).as_ref().ok()
}

/// Checks for Intel's `libxess.dll` in `LARP_XESS_PATH` or `xess\` beside `larp.exe`.
/// `Ok`: a short line for the log; `Err`: why XeSS cannot answer in this run.
pub fn prepare() -> Result<String, String> {
    LINE.get_or_init(|| {
        API.get_or_init(load).as_ref().map_err(Clone::clone)?;
        let dir = crate::xefg::dll_dir().map(|d| d.display().to_string()).unwrap_or_default();
        let ver = VERSION.get().map_or("unknown", String::as_str);
        Ok(format!("XeSS {ver} from {dir}"))
    })
    .clone()
}

/// Whether `libxess.dll` loaded cleanly in this run.
pub fn ready() -> bool {
    LINE.get().is_some_and(Result::is_ok)
}

/// Loaded XeSS-SR SDK version (`major.minor.patch`).
pub fn version() -> Option<String> {
    ready().then(|| VERSION.get().cloned()).flatten()
}

unsafe extern "C" fn log(message: *const c_char, level: u32) {
    if message.is_null() {
        return;
    }
    // SAFETY: the SDK passes a terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    if level >= 3 {
        tracing::warn!(%text, "XeSS");
    } else {
        tracing::info!(%text, "XeSS");
    }
}

struct Session {
    handle: Handle,
    upscale: [u32; 2],
    quality: i32,
    flags: u32,
}

// SAFETY: only accessed under Context's session mutex, and dropped only after GPU lists finish.
unsafe impl Send for Session {}
unsafe impl Sync for Session {}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(api) = api()
            && !self.handle.is_null()
        {
            // SAFETY: live handle, no command list in flight (held on HostList until completion).
            unsafe { (api.destroy_context)(self.handle) };
            DESTROYED.fetch_add(1, Relaxed);
        }
    }
}

struct State {
    session: Option<Arc<Session>>,
    refused: Option<([u32; 2], i32, u32)>,
    last_dispatch: u64,
    needs_reset: bool,
    last_mv_scale: [f32; 2],
    last_exposure_mul: f32,
}

pub(crate) struct Context {
    state: Mutex<State>,
    dispatches: AtomicU64,
}

pub(crate) fn create() -> Context {
    Context {
        state: Mutex::new(State {
            session: None,
            refused: None,
            last_dispatch: 0,
            needs_reset: true,
            last_mv_scale: [1.0, 1.0],
            last_exposure_mul: 1.0,
        }),
        dispatches: AtomicU64::new(0),
    }
}

fn quality_for(render: [u32; 2], upscale: [u32; 2]) -> i32 {
    if upscale[0] == 0 || render[0] == 0 {
        return QUALITY_QUALITY;
    }
    let ratio = render[0] as f32 / upscale[0] as f32;
    if ratio >= 0.95 {
        QUALITY_AA
    } else if ratio >= 0.82 {
        QUALITY_ULTRA_QUALITY_PLUS
    } else if ratio >= 0.72 {
        QUALITY_ULTRA_QUALITY
    } else if ratio >= 0.62 {
        QUALITY_QUALITY
    } else if ratio >= 0.54 {
        QUALITY_BALANCED
    } else if ratio >= 0.42 {
        QUALITY_PERFORMANCE
    } else {
        QUALITY_ULTRA_PERFORMANCE
    }
}

fn init_flags(ctx_flags: u32, auto_exposure: bool) -> u32 {
    let hdr = ctx_flags & FFX_HDR != 0;
    let mut flags = 0;
    if ctx_flags & FFX_DISPLAY_RESOLUTION_MV != 0 {
        flags |= INIT_HIGH_RES_MV;
    }
    if ctx_flags & FFX_DEPTH_INVERTED != 0 {
        flags |= INIT_INVERTED_DEPTH;
    }
    if ctx_flags & FFX_MV_JITTERED != 0 {
        flags |= INIT_JITTERED_MV;
    }
    if !hdr {
        flags |= INIT_LDR_INPUT_COLOR;
    } else if auto_exposure {
        flags |= INIT_ENABLE_AUTOEXPOSURE;
    } else {
        flags |= INIT_EXPOSURE_SCALE_TEXTURE;
    }
    flags
}

fn make_session(api: &Api, upscale: [u32; 2], quality: i32, flags: u32) -> Option<Session> {
    let host = crate::host::host()?;
    let mut handle: Handle = std::ptr::null_mut();
    // SAFETY: a live D3D12 device and room for the context handle.
    let code = unsafe { (api.create_context)(host.device.as_raw(), &mut handle) };
    if code < SUCCESS || handle.is_null() {
        REFUSED.fetch_add(1, Relaxed);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::error!(code, "XeSS: xessD3D12CreateContext failed (said once)");
        }
        return None;
    }
    // SAFETY: live handle.
    unsafe { (api.set_logging)(handle, LOG_WARNING, log) };
    let params = InitParams {
        output_resolution: upscale,
        quality_setting: quality,
        init_flags: flags,
        creation_node_mask: 1,
        visible_node_mask: 1,
        temp_buffer_heap: std::ptr::null_mut(),
        buffer_heap_offset: 0,
        temp_texture_heap: std::ptr::null_mut(),
        texture_heap_offset: 0,
        pipeline_library: std::ptr::null_mut(),
    };
    // SAFETY: live handle and populated InitParams.
    let init_code = unsafe { (api.init)(handle, &params) };
    if init_code < SUCCESS {
        REFUSED.fetch_add(1, Relaxed);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::error!(code = init_code, ?upscale, quality, flags = format_args!("{flags:#x}"), "XeSS: xessD3D12Init failed (said once)");
        }
        // SAFETY: newly created unused handle.
        unsafe { (api.destroy_context)(handle) };
        return None;
    }
    CREATED.fetch_add(1, Relaxed);
    tracing::info!(
        version = VERSION.get().map_or("?", String::as_str),
        upscale = format_args!("{}x{}", upscale[0], upscale[1]),
        quality,
        flags = format_args!("{flags:#x}"),
        "XeSS: session initialized"
    );
    Some(Session {
        handle,
        upscale,
        quality,
        flags,
    })
}

fn once_failed(result: i32) {
    FAILED.fetch_add(1, Relaxed);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::error!(
            result,
            "XeSS: xessD3D12Execute failed; the title's upscaled picture is not written (said once; counted)"
        );
    }
}

pub(crate) fn dispatch(ctx: &Context, ctx_flags: u32, desc: *const u8, title_list: This) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: XeSS dispatch");
    // SAFETY: the title's description of this type.
    let title = unsafe { desc.cast::<DispatchUpscale>().read_unaligned() };
    let Some(api) = api() else {
        SKIPPED.fetch_add(1, Relaxed);
        return ffx::ERROR;
    };
    let dispatch_id = ctx.dispatches.fetch_add(1, Relaxed).wrapping_add(1);
    let mut code = ffx::ERROR;
    let mut ran = false;
    crate::list::with_state(title_list, |list, state| {
        ran = true;
        crate::cardzones::own(list, "layer: upscaler (XeSS)");
        let named = title.resources.map(|r| r.resource as This);
        let color = crate::dlss::input_resource(list, named[0]);
        let depth = crate::dlss::input_resource(list, named[1]);
        let vectors = crate::dlss::input_resource(list, named[2]);
        let exposure = crate::dlss::input_resource(list, named[3]);
        let out = crate::dlss::output_resource(list, named[6]);
        let (Some(color), Some(depth), Some(vectors), Some(out)) = (color, depth, vectors, out) else {
            SKIPPED.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    colour = color.is_some(),
                    depth = depth.is_some(),
                    motion_vectors = vectors.is_some(),
                    output = out.is_some(),
                    "XeSS: a dispatch recorded nothing; a resource the title named has no host copy (false), and the output keeps what it had (said once; counted)"
                );
            }
            return;
        };
        let auto_exposure = ctx_flags & FFX_AUTO_EXPOSURE != 0 || exposure.is_none();
        let flags = init_flags(ctx_flags, auto_exposure);
        let quality = quality_for(title.render, title.upscale);
        let key = (title.upscale, quality, flags);

        let mut guard = ctx.state.lock().unwrap_or_else(|e| e.into_inner());
        let matches = guard.session.as_ref().is_some_and(|s| (s.upscale, s.quality, s.flags) == key);
        if !matches {
            if guard.refused == Some(key) {
                return;
            }
            crate::cardzones::own(list, "layer: XeSS upscaling");
            if let Some(session) = make_session(api, title.upscale, quality, flags) {
                guard.refused = None;
                guard.session = Some(Arc::new(session));
                guard.needs_reset = true;
                guard.last_mv_scale = [1.0, 1.0];
                guard.last_exposure_mul = 1.0;
            } else {
                guard.refused = Some(key);
                guard.session = None;
                return;
            }
        }
        let Some(session_arc) = guard.session.clone() else { return };
        let missed = guard.last_dispatch != 0 && guard.last_dispatch.wrapping_add(1) != dispatch_id;
        let reset = title.reset != 0 || guard.needs_reset || missed;

        let mv_scale = [
            if title.vectors_scale[0] == 0.0 { 1.0 } else { title.vectors_scale[0] },
            if title.vectors_scale[1] == 0.0 { 1.0 } else { title.vectors_scale[1] },
        ];
        let exposure_mul = if title.pre_exposure.is_finite() && title.pre_exposure > 0.0 {
            1.0 / title.pre_exposure
        } else {
            1.0
        };

        // `guard` serializes dispatches against the active Session handle.
        let handle = session_arc.handle;
        if mv_scale != guard.last_mv_scale {
            // SAFETY: live handle serialized by `guard`.
            unsafe { (api.set_velocity_scale)(handle, mv_scale[0], mv_scale[1]) };
            guard.last_mv_scale = mv_scale;
        }
        if exposure_mul != guard.last_exposure_mul {
            // SAFETY: live handle serialized by `guard`.
            unsafe { (api.set_exposure_multiplier)(handle, exposure_mul) };
            guard.last_exposure_mul = exposure_mul;
        }

        let exec = ExecuteParams {
            color_texture: color.as_raw(),
            velocity_texture: vectors.as_raw(),
            depth_texture: depth.as_raw(),
            exposure_scale_texture: if flags & INIT_EXPOSURE_SCALE_TEXTURE != 0 {
                exposure.map_or(std::ptr::null_mut(), ID3D12Resource::as_raw)
            } else {
                std::ptr::null_mut()
            },
            responsive_pixel_mask_texture: std::ptr::null_mut(),
            output_texture: out.as_raw(),
            jitter_offset_x: title.jitter[0],
            jitter_offset_y: title.jitter[1],
            exposure_scale: 1.0,
            reset_history: u32::from(reset),
            input_width: title.render[0],
            input_height: title.render[1],
            input_color_base: [0, 0],
            input_motion_vector_base: [0, 0],
            input_depth_base: [0, 0],
            input_responsive_mask_base: [0, 0],
            reserved0: [0, 0],
            output_color_base: [0, 0],
            descriptor_heap: std::ptr::null_mut(),
            descriptor_heap_offset: 0,
        };

        crate::cardzones::own(list, "layer: XeSS upscaling");
        // SAFETY: live handle, open host command list, and host resources in NON_PIXEL_SHADER_RESOURCE / UNORDERED_ACCESS.
        let result = unsafe { (api.execute)(handle, list.list.as_raw(), &exec) };
        guard.last_dispatch = dispatch_id;
        guard.needs_reset = result < SUCCESS;
        drop(guard);

        state.after_foreign(list);
        list.hold(Box::new(session_arc));
        if result < SUCCESS {
            once_failed(result);
            crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
            return;
        }
        EVALUATED.fetch_add(1, Relaxed);
        RESETS.fetch_add(u64::from(reset), Relaxed);
        code = ffx::OK;
        crate::sharpen::record(list, state, out.as_raw(), ctx_flags & FFX_HDR != 0);
        crate::dlssfg::dispatched(
            list,
            title_list,
            &crate::dlssfg::Dispatched {
                depth: named[1],
                vectors: named[2],
                render: title.render,
                upscale: title.upscale,
                vectors_scale: title.vectors_scale,
                jitter: title.jitter,
                reset,
                planes: title.planes,
                fov: title.fov,
                depth_inverted: ctx_flags & FFX_DEPTH_INVERTED != 0,
                vectors_jittered: ctx_flags & FFX_MV_JITTERED != 0,
                vectors_at_output: ctx_flags & FFX_DISPLAY_RESOLUTION_MV != 0,
            },
        );
        crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
    });
    if !ran {
        SKIPPED.fetch_add(1, Relaxed);
    }
    code
}

/// The XeSS part of the upscaler's report line (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) -> String {
    let per = |v: &AtomicU64| v.swap(0, Relaxed) as f64 / frames;
    format!(
        "XeSS {:.2} dispatched, {:.2} failed, {:.2} resets, {:.2} skipped; since the start {} sessions made, {} destroyed, {} refused",
        per(&EVALUATED),
        per(&FAILED),
        per(&RESETS),
        per(&SKIPPED),
        CREATED.load(Relaxed),
        DESTROYED.load(Relaxed),
        REFUSED.load(Relaxed),
    )
}
