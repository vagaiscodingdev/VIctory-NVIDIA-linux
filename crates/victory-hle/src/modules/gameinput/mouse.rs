//! Foreground PC controls for a title window (`VICTORY_PC_CONTROLS=1`).
//!
//! Frame-synchronized mouse-to-stick integration:
//! - Raw `WM_INPUT` mouse deltas accumulate continuously across all OS/USB packets
//!   without being drained or decayed by the 8 ms background GameInput poll thread.
//! - On each game frame (`IGameInput::GetCurrentReading`), `sample_for_frame()`
//!   consumes the full integrated delta over actual frame `dt`, coalescing multiple
//!   same-frame subsystem queries (`< 4 ms`) so camera and HUD see the same input.
//! - Re-centers the hidden cursor when locked so XWayland/Hyprland never hits
//!   window borders, with automatic `GetCursorPos` warp fallback if raw input is
//!   absent.
//! - `F5` switches On-Foot / Driving layouts (`F` auto-toggles); `F2` / `` ` `` / `F6`
//!   toggles mouse lock; `Esc` releases cursor cleanly; clicking inside re-locks.

use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_F2, VK_F5, VK_F6, VK_LBUTTON, VK_MBUTTON, VK_OEM_3, VK_RBUTTON,
};
use windows_sys::Win32::UI::Input::{
    GetRawInputData, MOUSE_MOVE_ABSOLUTE, MOUSE_VIRTUAL_DESKTOP, RAWINPUT, RAWINPUTDEVICE,
    RAWINPUTHEADER, RID_INPUT, RIM_TYPEMOUSE, RegisterRawInputDevices,
};
use windows_sys::Win32::UI::WindowsAndMessaging as wm;
use windows_sys::core::w;

use super::{
    DOWN, KeyState, LEFT, LEFT_SHOULDER, PadState, RIGHT, RIGHT_SHOULDER, RIGHT_STICK, UP, lock,
    merged, pc_keyboard,
};

/// Native KB/M mode (`VICTORY_NATIVE_INPUT=1`): keys + mouse buttons + scroll
/// wheel feed the title's native keyboard action bindings (`keyboard_events.rs`),
/// while raw mouse motion drives frame-locked camera / map / menu / wheel.
pub(super) fn native_input() -> bool {
    static NATIVE: OnceLock<bool> = OnceLock::new();
    *NATIVE.get_or_init(|| std::env::var_os("VICTORY_NATIVE_INPUT").is_none_or(|s| s != "0"))
}

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("VICTORY_PC_CONTROLS").is_some_and(|s| s == "1") || native_input()
    })
}

/// Mouse look sensitivity multiplier (`VICTORY_MOUSE_SENS`, default `1.0`).
pub(super) fn sensitivity() -> f32 {
    static SCALE: LazyLock<f32> = LazyLock::new(|| {
        std::env::var("VICTORY_MOUSE_SENS")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0)
    });
    *SCALE
}

/// Invert vertical mouse look (`VICTORY_MOUSE_INVERT_Y=1`).
fn invert_y() -> bool {
    static INVERT: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VICTORY_MOUSE_INVERT_Y").is_some_and(|v| v == "1"));
    *INVERT
}

/// Frame-synchronized mouse-to-right-stick integrator.
/// Accumulates every mouse packet between actual game `GetCurrentReading` frames,
/// coalesces repeated queries within the same frame (< 4 ms), and maps angular
/// velocity through the title's inner stick deadzone (~0.16) with a smooth power curve.
#[derive(Default)]
struct Motion {
    pending: [f32; 2],
    velocity: [f32; 2],
    last_stick: [f32; 2],
    sampled: Option<Instant>,
    last_raw: Option<Instant>,
    idle_frames: u8,
}

impl Motion {
    fn add(&mut self, dx: f32, dy: f32, now: Instant, from_raw: bool) {
        if dx != 0.0 || dy != 0.0 {
            self.pending[0] += dx;
            self.pending[1] -= dy;
            if from_raw {
                self.last_raw = Some(now);
            }
        }
    }

    fn reset(&mut self) {
        self.pending = [0.0; 2];
        self.velocity = [0.0; 2];
        self.last_stick = [0.0; 2];
        self.idle_frames = 0;
    }

    /// Consumes accumulated mouse deltas once per game frame. Multiple queries
    /// within 4 ms (same game frame across the title's camera/HUD subsystems) receive
    /// the exact same stick vector instead of draining to zero.
    fn sample_frame(&mut self, now: Instant, sens: f32, invert: bool) -> [f32; 2] {
        if let Some(prev) = self.sampled
            && now.duration_since(prev) < Duration::from_millis(4)
        {
            return self.last_stick;
        }
        let dt = self
            .sampled
            .replace(now)
            .map_or(0.033, |t| now.duration_since(t).as_secs_f32())
            .clamp(0.008, 0.150);

        let mut deltas = std::mem::take(&mut self.pending);
        if invert {
            deltas[1] = -deltas[1];
        }
        deltas[0] *= sens;
        deltas[1] *= sens;

        let moved = deltas[0] != 0.0 || deltas[1] != 0.0;
        if !moved {
            self.idle_frames = self.idle_frames.saturating_add(1);
            if self.idle_frames >= 2 {
                self.velocity = [0.0; 2];
                self.last_stick = [0.0; 2];
                return [0.0; 2];
            }
            // One brief half-decay frame bridges slight USB/Wayland packet jitter
            // before stopping cleanly with zero drift.
            self.velocity[0] *= 0.35;
            self.velocity[1] *= 0.35;
        } else {
            self.idle_frames = 0;
            // Convert integrated pixels over this frame into normalized angular velocity.
            let target_x = deltas[0] / (dt * 1050.0);
            let target_y = deltas[1] / (dt * 1050.0);
            let blend = 0.72_f32;
            self.velocity[0] += blend * (target_x - self.velocity[0]);
            self.velocity[1] += blend * (target_y - self.velocity[1]);
        }

        let [x, y] = self.velocity;
        let len = x.hypot(y);
        if len < 0.004 {
            self.last_stick = [0.0; 2];
            return [0.0; 2];
        }
        // The title's camera stick deadzone (~0.16) + slightly sub-linear response curve so
        // fine micro-aim crosses deadzone smoothly while fast flicks hit full speed.
        let shaped = len.min(1.0).powf(0.85);
        let gain = (0.16 + 0.84 * shaped) / len;
        self.last_stick = [(x * gain).clamp(-1.0, 1.0), (y * gain).clamp(-1.0, 1.0)];
        self.last_stick
    }
}

/// Mouse motion -> D-pad steps in pause/settings menus (native KB/M mode).
#[derive(Default)]
pub(super) struct MenuStepper {
    acc_x: i32,
    acc_y: i32,
    last_motion: u64,
}

impl MenuStepper {
    const STEP_X: i32 = 56;
    const STEP_Y: i32 = 42;
    const IDLE_US: u64 = 250_000;

    pub(super) fn clear(&mut self) {
        self.acc_x = 0;
        self.acc_y = 0;
        self.last_motion = 0;
    }

    pub(super) fn step(&mut self, now_us: u64, (dx, dy): (i32, i32)) -> u32 {
        if now_us.saturating_sub(self.last_motion) > Self::IDLE_US {
            self.acc_x = 0;
            self.acc_y = 0;
        }
        if dx != 0 || dy != 0 {
            self.acc_x = self.acc_x.saturating_add(dx);
            self.acc_y = self.acc_y.saturating_add(dy);
            self.last_motion = now_us;
        }
        let mut bits = 0u32;
        if self.acc_y <= -Self::STEP_Y {
            bits |= UP;
            self.acc_y += Self::STEP_Y;
            self.acc_x = 0;
        } else if self.acc_y >= Self::STEP_Y {
            bits |= DOWN;
            self.acc_y -= Self::STEP_Y;
            self.acc_x = 0;
        } else if self.acc_x <= -Self::STEP_X {
            bits |= LEFT;
            self.acc_x += Self::STEP_X;
            self.acc_y = 0;
        } else if self.acc_x >= Self::STEP_X {
            bits |= RIGHT;
            self.acc_x -= Self::STEP_X;
            self.acc_y = 0;
        }
        bits
    }
}

/// Virtual radial stick for Weapon Wheel / Radio Wheel selection in native mode.
#[derive(Default)]
pub(super) struct WheelStick {
    x: f32,
    y: f32,
}

impl WheelStick {
    const RADIUS: f32 = 95.0;
    const DEAD_ZONE: f32 = 0.14;

    pub(super) fn clear(&mut self) {
        self.x = 0.0;
        self.y = 0.0;
    }

    pub(super) fn step(&mut self, (dx, dy): (i32, i32), sensitivity: f32) -> (f32, f32) {
        let scale = sensitivity.max(0.2) / Self::RADIUS;
        self.x += (dx as f32) * scale;
        self.y -= (dy as f32) * scale;
        let len = self.x.hypot(self.y);
        if len > 1.0 {
            self.x /= len;
            self.y /= len;
        }
        if len < Self::DEAD_ZONE {
            (0.0, 0.0)
        } else {
            (self.x, self.y)
        }
    }
}

/// Snapshot returned to `gameinput.rs` in `VICTORY_NATIVE_INPUT=1` mode.
#[derive(Default)]
pub(super) struct NativeMouse {
    /// Held mouse buttons bitmask: bit 0=LMB, 1=RMB, 2=MMB, 3=X1, 4=X2.
    pub(super) buttons: u8,
    /// Scroll wheel notches since previous poll (+up, -down).
    pub(super) wheel: i32,
    /// Raw integer motion since previous poll (down positive), for menus/wheels.
    pub(super) raw: (i32, i32),
    /// Last frame-sampled right stick value.
    pub(super) stick: [f32; 2],
}

#[derive(Default)]
struct Capture {
    window: usize,
    clip: Option<RECT>,
    center: Option<POINT>,
    pending_warp: Option<(i32, i32, Instant)>,
    motion: Motion,
    raw_delta: (i32, i32),
    wheel: i32,
    absolute: Option<(usize, i32, i32)>,
    blocked: u8,
    last_flags: usize,
}

static CAPTURE: LazyLock<Mutex<Capture>> = LazyLock::new(|| Mutex::new(Capture::default()));
static DRIVING: AtomicBool = AtomicBool::new(false);
static WANTED: AtomicBool = AtomicBool::new(true);
static RAW: OnceLock<bool> = OnceLock::new();

/// Whether `F` (enter / exit vehicle) also switches the W/S layout between
/// on foot and driving: on unless `VICTORY_AUTO_DRIVE=0`.
fn auto_drive() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_AUTO_DRIVE").map_or(true, |v| v.trim() != "0"))
}

pub(in crate::modules) fn install(hwnd: HWND) {
    if !enabled() {
        return;
    }
    // SAFETY: window creation calls us with a live title window. A child
    // cannot own pointer capture or advertise the desktop controller profile.
    unsafe {
        if wm::GetAncestor(hwnd, wm::GA_ROOT) != hwnd {
            return;
        }
        wm::SetPropW(hwnd, w!("victory.pc_controls"), 1usize as _);
    }
    RAW.get_or_init(|| {
        let mouse = RAWINPUTDEVICE {
            usUsagePage: 1,
            usUsage: 2,
            dwFlags: 0,
            hwndTarget: null_mut(),
        };
        // SAFETY: one device descriptor of the advertised size.
        let ok =
            unsafe { RegisterRawInputDevices(&mouse, 1, size_of::<RAWINPUTDEVICE>() as u32) } != 0;
        if !ok {
            tracing::warn!(
                "could not register foreground raw mouse input; using cursor-warp fallback"
            );
        }
        ok
    });
    acquire(hwnd);
}

fn mouse_buttons() -> u8 {
    // SAFETY: queries of physical mouse button state (LMB, RMB, MMB, X1, X2).
    unsafe {
        u8::from(GetAsyncKeyState(VK_LBUTTON.into()) < 0)
            | (u8::from(GetAsyncKeyState(VK_RBUTTON.into()) < 0) << 1)
            | (u8::from(GetAsyncKeyState(VK_MBUTTON.into()) < 0) << 2)
            | (u8::from(GetAsyncKeyState(0x05) < 0) << 3)
            | (u8::from(GetAsyncKeyState(0x06) < 0) << 4)
    }
}

fn clip_to_client(hwnd: HWND) -> Option<(RECT, POINT)> {
    let mut rect = RECT::default();
    let mut start = POINT::default();
    // SAFETY: a live title window; the rectangles and points are writable.
    unsafe {
        if wm::GetClientRect(hwnd, &mut rect) == 0 || rect.right <= 1 || rect.bottom <= 1 {
            return None;
        }
        let mut end = POINT {
            x: rect.right,
            y: rect.bottom,
        };
        if ClientToScreen(hwnd, &mut start) == 0 || ClientToScreen(hwnd, &mut end) == 0 {
            return None;
        }
        let bounds = RECT {
            left: start.x,
            top: start.y,
            right: end.x,
            bottom: end.y,
        };
        let center = POINT {
            x: (bounds.left + bounds.right) / 2,
            y: (bounds.top + bounds.bottom) / 2,
        };
        let _ = wm::ClipCursor(&bounds);
        Some((bounds, center))
    }
}

fn recenter(center: POINT) -> POINT {
    // SAFETY: repositions cursor inside our focused clipped client area and
    // reads back the actual position (DPI / Wayland safe).
    unsafe {
        let _ = wm::SetCursorPos(center.x, center.y);
        let mut actual = center;
        if wm::GetCursorPos(&mut actual) != 0 {
            actual
        } else {
            center
        }
    }
}

fn acquire(hwnd: HWND) {
    if !WANTED.load(Relaxed) {
        return;
    }
    // SAFETY: queries of the foreground and the supplied window.
    if unsafe {
        wm::GetForegroundWindow() != hwnd
            || wm::GetAncestor(hwnd, wm::GA_ROOT) != hwnd
            || wm::IsIconic(hwnd) != 0
    } {
        return;
    }
    let mut state = lock(&CAPTURE);
    if state.window == hwnd as usize {
        return;
    }
    let Some((clip, center)) = clip_to_client(hwnd) else {
        return;
    };
    let anchor = recenter(center);
    *state = Capture {
        window: hwnd as usize,
        clip: Some(clip),
        center: Some(anchor),
        blocked: mouse_buttons(),
        ..Capture::default()
    };
    // SAFETY: an integer flag on our own window and a temporary invisible cursor.
    unsafe {
        wm::SetPropW(hwnd, w!("victory.mouse_look"), 1usize as _);
        if DRIVING.load(Relaxed) {
            wm::SetPropW(hwnd, w!("victory.driving_keys"), 1usize as _);
        }
        wm::SetCursor(null_mut());
    }
}

fn release(hwnd: HWND) {
    let mut state = lock(&CAPTURE);
    if state.window != hwnd as usize || hwnd.is_null() {
        return;
    }
    // SAFETY: the rectangle is writable and we clear only our own clip/properties.
    unsafe {
        let mut current = RECT::default();
        if let Some(ours) = state.clip
            && wm::GetClipCursor(&mut current) != 0
            && (current.left, current.top, current.right, current.bottom)
                == (ours.left, ours.top, ours.right, ours.bottom)
        {
            wm::ClipCursor(null());
        }
        wm::RemovePropW(hwnd, w!("victory.mouse_look"));
        wm::RemovePropW(hwnd, w!("victory.pc_buttons"));
        if wm::GetForegroundWindow() == hwnd {
            wm::SetCursor(wm::LoadCursorW(null_mut(), wm::IDC_ARROW));
        }
    }
    state.motion.reset();
    *state = Capture::default();
}

fn toggle_capture(hwnd: HWND) {
    let captured = !WANTED.fetch_xor(true, Relaxed);
    if captured {
        acquire(hwnd);
    } else {
        release(hwnd);
    }
    tracing::info!(captured, "mouse look capture toggled");
}

fn raw_motion(hwnd: HWND, handle: LPARAM) -> bool {
    let mut state = lock(&CAPTURE);
    if state.window != hwnd as usize {
        return false;
    }
    let mut packet = RAWINPUT::default();
    let mut size = size_of::<RAWINPUT>() as u32;
    // SAFETY: WM_INPUT supplied the handle, and packet is a fixed-size, aligned mouse buffer.
    let read = unsafe {
        GetRawInputData(
            handle as _,
            RID_INPUT,
            (&raw mut packet).cast(),
            &mut size,
            size_of::<RAWINPUTHEADER>() as u32,
        )
    };
    if read == u32::MAX
        || read
            < (size_of::<RAWINPUTHEADER>() + size_of::<windows_sys::Win32::UI::Input::RAWMOUSE>())
                as u32
        || packet.header.dwType != RIM_TYPEMOUSE
    {
        return false;
    }
    // SAFETY: the header selects the mouse member.
    let mouse = unsafe { packet.data.mouse };
    let (x, y) = (mouse.lLastX, mouse.lLastY);
    let now = Instant::now();
    // Ignore synthetic WM_INPUT packets Wine/XWayland may emit right after
    // SetCursorPos warps the hidden cursor back to the client center.
    if mouse.usFlags & MOUSE_MOVE_ABSOLUTE == 0
        && let Some((wx, wy, at)) = state.pending_warp
    {
        if now.duration_since(at) > Duration::from_millis(50) {
            state.pending_warp = None;
        } else if (x - wx).abs() <= 2 && (y - wy).abs() <= 2 && (wx != 0 || wy != 0) {
            state.pending_warp = None;
            return true;
        }
    }
    let (dx, dy) = if mouse.usFlags & MOUSE_MOVE_ABSOLUTE == 0 {
        state.absolute = None;
        (x as f32, y as f32)
    } else {
        let device = packet.header.hDevice as usize;
        let last = state.absolute.replace((device, x, y));
        let Some((previous, px, py)) = last else {
            return true;
        };
        if previous != device {
            return true;
        }
        let (w, h) = if mouse.usFlags & MOUSE_VIRTUAL_DESKTOP != 0 {
            (wm::SM_CXVIRTUALSCREEN, wm::SM_CYVIRTUALSCREEN)
        } else {
            (wm::SM_CXSCREEN, wm::SM_CYSCREEN)
        };
        // SAFETY: read-only desktop metrics.
        unsafe {
            (
                (x - px) as f32 * wm::GetSystemMetrics(w) as f32 / 65535.0,
                (y - py) as f32 * wm::GetSystemMetrics(h) as f32 / 65535.0,
            )
        }
    };
    state.motion.add(dx, dy, now, true);
    state.raw_delta.0 = state.raw_delta.0.saturating_add(dx.round() as i32);
    state.raw_delta.1 = state.raw_delta.1.saturating_add(dy.round() as i32);
    // Capture scroll wheel notches (RI_MOUSE_WHEEL = 0x0400) for native KB/M mode.
    const RI_MOUSE_WHEEL: u16 = 0x0400;
    // SAFETY: reading union members of RAWMOUSE from valid WM_INPUT packet.
    let btn_flags = unsafe { mouse.Anonymous.Anonymous.usButtonFlags };
    if btn_flags & RI_MOUSE_WHEEL != 0 {
        let delta = unsafe { mouse.Anonymous.Anonymous.usButtonData } as i16;
        let notches = if delta.abs() >= 120 {
            i32::from(delta / 120)
        } else {
            i32::from(delta.signum())
        };
        state.wheel = state.wheel.saturating_add(notches);
    }
    // Keep the hidden cursor away from client borders under XWayland/Hyprland so
    // relative motion never stalls against a screen edge.
    if let Some(clip) = state.clip {
        let center = POINT {
            x: (clip.left + clip.right) / 2,
            y: (clip.top + clip.bottom) / 2,
        };
        let mut pos = POINT::default();
        // SAFETY: query + recenter inside our focused clipped client area.
        if unsafe { wm::GetCursorPos(&mut pos) } != 0
            && ((pos.x - center.x).abs() > 48 || (pos.y - center.y).abs() > 48)
        {
            let actual = recenter(center);
            state.pending_warp = Some((actual.x - pos.x, actual.y - pos.y, Instant::now()));
            state.center = Some(actual);
        }
    }
    true
}

pub(in crate::modules) fn window_message(
    hwnd: HWND,
    msg: u32,
    wp: WPARAM,
    lp: LPARAM,
) -> Option<LRESULT> {
    if !enabled() {
        return None;
    }
    match msg {
        wm::WM_INPUT if raw_motion(hwnd, lp) => {
            // SAFETY: raw input handled above; Windows requires foreground input cleanup.
            return Some(unsafe { wm::DefWindowProcW(hwnd, msg, wp, lp) });
        }
        wm::WM_SETFOCUS => acquire(hwnd),
        wm::WM_ACTIVATE if (wp as u16) != wm::WA_INACTIVE as u16 => acquire(hwnd),
        wm::WM_ACTIVATEAPP if wp == 0 => release(hwnd),
        wm::WM_KILLFOCUS | wm::WM_ENTERSIZEMOVE => release(hwnd),
        wm::WM_LBUTTONDOWN | wm::WM_RBUTTONDOWN => {
            WANTED.store(true, Relaxed);
            acquire(hwnd);
        }
        wm::WM_MOUSEMOVE => {
            if WANTED.load(Relaxed) && lock(&CAPTURE).window != hwnd as usize {
                acquire(hwnd);
            }
        }
        wm::WM_NCDESTROY => {
            release(hwnd);
            // SAFETY: remove the properties while the title window still exists.
            unsafe {
                wm::RemovePropW(hwnd, w!("victory.pc_controls"));
                wm::RemovePropW(hwnd, w!("victory.driving_keys"));
            }
        }
        wm::WM_EXITSIZEMOVE => acquire(hwnd),
        wm::WM_SIZE if wp == wm::SIZE_MINIMIZED as usize => release(hwnd),
        wm::WM_MOVE | wm::WM_SIZE => {
            let mut state = lock(&CAPTURE);
            if state.window == hwnd as usize {
                if let Some((clip, center)) = clip_to_client(hwnd) {
                    state.clip = Some(clip);
                    state.center = Some(recenter(center));
                }
            }
        }
        wm::WM_KEYDOWN if wp == 0x1B && lp & (1 << 30) == 0 && !native_input() => {
            if WANTED.swap(false, Relaxed) {
                release(hwnd);
                tracing::info!(captured = false, "mouse look capture released on Esc");
            }
        }
        wm::WM_KEYDOWN
            if wp == usize::from(b'F')
                && lp & (1 << 30) == 0
                && auto_drive()
                && !native_input() =>
        {
            let driving = !DRIVING.fetch_xor(true, Relaxed);
            tracing::info!(
                driving,
                "PC controls layout switched by F (enter/exit vehicle)"
            );
            // SAFETY: integer flag on this window.
            unsafe {
                if driving {
                    wm::SetPropW(hwnd, w!("victory.driving_keys"), 1usize as _);
                } else {
                    wm::RemovePropW(hwnd, w!("victory.driving_keys"));
                }
            }
        }
        wm::WM_KEYDOWN if wp == usize::from(VK_F5) && !native_input() => {
            if lp & (1 << 30) == 0 {
                let was_driving = DRIVING.fetch_xor(true, Relaxed);
                let driving = !was_driving;
                tracing::info!(driving, "PC controls layout switched");
                // SAFETY: integer flag on this window.
                unsafe {
                    if was_driving {
                        wm::RemovePropW(hwnd, w!("victory.driving_keys"));
                    } else {
                        wm::SetPropW(hwnd, w!("victory.driving_keys"), 1usize as _);
                    }
                }
            }
            return Some(0);
        }
        wm::WM_KEYDOWN
            if wp == usize::from(VK_F6)
                || wp == usize::from(VK_F2)
                || wp == usize::from(VK_OEM_3) =>
        {
            if lp & (1 << 30) == 0 {
                toggle_capture(hwnd);
            }
            return Some(0);
        }
        wm::WM_SETCURSOR
            if (lp as u16) == wm::HTCLIENT as u16 && lock(&CAPTURE).window == hwnd as usize =>
        {
            // SAFETY: hides the cursor inside our focused client area.
            unsafe {
                wm::SetCursor(null_mut());
            }
            return Some(1);
        }
        _ => (),
    }
    None
}

fn mouse_pad(pressed: u8, right_x: f32, right_y: f32, driving: bool) -> PadState {
    let mut pad = PadState {
        right_x,
        right_y,
        ..PadState::default()
    };
    if pressed & 4 != 0 {
        pad.buttons |= RIGHT_STICK;
    }
    if driving {
        if pressed & 1 != 0 {
            pad.buttons |= LEFT_SHOULDER;
        }
        if pressed & 2 != 0 {
            pad.buttons |= RIGHT_SHOULDER;
        }
    } else {
        pad.left_trigger = f32::from((pressed >> 1) & 1);
        pad.right_trigger = f32::from(pressed & 1);
    }
    pad
}

/// Called by the 8 ms background poll thread: updates keyboard + mouse buttons
/// and cursor-warp fallback WITHOUT draining `pending` raw mouse deltas (which
/// are consumed directly on each game frame by [`sample_for_frame`]).
pub(super) fn read(keys: &[KeyState]) -> PadState {
    let driving = DRIVING.load(Relaxed);
    let keyboard = pc_keyboard(keys, driving);
    let mut state = lock(&CAPTURE);
    let window = state.window as HWND;
    // SAFETY: only the focused title receives physical mouse inputs.
    if window.is_null() || unsafe { wm::GetForegroundWindow() } != window {
        return keyboard;
    }
    let now = Instant::now();
    // Fallback cursor-warp delta path if WM_INPUT hasn't fired recently (e.g.
    // Wayland/XWayland without relative-pointer raw input).
    let raw_quiet = state
        .motion
        .last_raw
        .is_none_or(|t| now.duration_since(t) > Duration::from_millis(250));
    if raw_quiet && let Some(clip) = state.clip {
        let center = POINT {
            x: (clip.left + clip.right) / 2,
            y: (clip.top + clip.bottom) / 2,
        };
        let mut pos = POINT::default();
        // SAFETY: query cursor position inside our focused window.
        if unsafe { wm::GetCursorPos(&mut pos) } != 0 {
            let anchor = state.center.unwrap_or(center);
            let (dx, dy) = ((pos.x - anchor.x) as f32, (pos.y - anchor.y) as f32);
            if dx != 0.0 || dy != 0.0 {
                state.motion.add(dx, dy, now, false);
                state.center = Some(recenter(center));
            }
        }
    }
    let held = mouse_buttons();
    state.blocked &= held;
    let pressed = held & !state.blocked;
    // Preserve last sampled right stick so 8 ms background polls never zero out
    // the camera stick between game frames.
    let [right_x, right_y] = state.motion.last_stick;
    let pad = merged(keyboard, mouse_pad(pressed, right_x, right_y, driving));
    let flags = pad.buttons as usize
        | (usize::from(pad.left_trigger > 0.0) << 16)
        | (usize::from(pad.right_trigger > 0.0) << 17)
        | (usize::from(pad.left_x != 0.0 || pad.left_y != 0.0) << 18)
        | (usize::from(pad.right_x != 0.0 || pad.right_y != 0.0) << 19);
    if flags != state.last_flags {
        // SAFETY: integer flag stored on the current title window.
        unsafe {
            wm::SetPropW(window, w!("victory.pc_buttons"), (flags + 1) as _);
        }
        state.last_flags = flags;
    }
    pad
}

/// Snapshot mouse buttons, wheel, raw delta, and last camera stick for
/// `VICTORY_NATIVE_INPUT=1` mode (with cursor-warp fallback when raw is quiet).
pub(super) fn read_native() -> NativeMouse {
    let mut state = lock(&CAPTURE);
    let window = state.window as HWND;
    // SAFETY: only the focused title receives physical mouse inputs.
    if window.is_null() || unsafe { wm::GetForegroundWindow() } != window {
        return NativeMouse::default();
    }
    let now = Instant::now();
    let raw_quiet = state
        .motion
        .last_raw
        .is_none_or(|t| now.duration_since(t) > Duration::from_millis(250));
    if raw_quiet && let Some(clip) = state.clip {
        let center = POINT {
            x: (clip.left + clip.right) / 2,
            y: (clip.top + clip.bottom) / 2,
        };
        let mut pos = POINT::default();
        // SAFETY: query cursor position inside our focused window.
        if unsafe { wm::GetCursorPos(&mut pos) } != 0 {
            let anchor = state.center.unwrap_or(center);
            let (dx, dy) = (pos.x - anchor.x, pos.y - anchor.y);
            if dx != 0 || dy != 0 {
                state.motion.add(dx as f32, dy as f32, now, false);
                state.raw_delta.0 = state.raw_delta.0.saturating_add(dx);
                state.raw_delta.1 = state.raw_delta.1.saturating_add(dy);
                state.center = Some(recenter(center));
            }
        }
    }
    let held = mouse_buttons();
    state.blocked &= held;
    let buttons = held & !state.blocked;
    let wheel = std::mem::take(&mut state.wheel);
    let raw = std::mem::take(&mut state.raw_delta);
    let stick = state.motion.last_stick;
    NativeMouse {
        buttons,
        wheel,
        raw,
        stick,
    }
}

/// Called directly from `IGameInput::GetCurrentReading` when the title polls
/// gamepad input for the current frame. Consumes all accumulated mouse deltas
/// since the previous game frame (with `< 4 ms` same-frame coalescing).
pub(super) fn sample_for_frame(base: PadState) -> PadState {
    let mut state = lock(&CAPTURE);
    let window = state.window as HWND;
    // SAFETY: foreground window query.
    if window.is_null() || unsafe { wm::GetForegroundWindow() } != window {
        return base;
    }
    let [right_x, right_y] = state
        .motion
        .sample_frame(Instant::now(), sensitivity(), invert_y());
    if native_input() {
        let in_menu = victory_loader::keyboard_events::IN_MENU.load(Relaxed);
        let in_map = victory_loader::keyboard_events::IN_MAP.load(Relaxed);
        let in_wheel = victory_loader::keyboard_events::IN_WHEEL.load(Relaxed);
        let mut pad = base;
        if in_menu {
            if in_map {
                if right_x.abs() > pad.left_x.abs() {
                    pad.left_x = right_x;
                }
                if right_y.abs() > pad.left_y.abs() {
                    pad.left_y = right_y;
                }
            }
            return pad;
        }
        if in_wheel {
            return pad;
        }
        // Never clobber an active physical gamepad's right stick with zero mouse delta.
        if right_x.abs() > pad.right_x.abs() {
            pad.right_x = right_x;
        }
        if right_y.abs() > pad.right_y.abs() {
            pad.right_y = right_y;
        }
        return pad;
    }
    // Replace only the right stick if the keyboard/fallback wasn't holding I/J/K/L,
    // otherwise keep whichever has larger magnitude.
    let mut pad = base;
    if right_x.abs() >= pad.right_x.abs() {
        pad.right_x = right_x;
    }
    if right_y.abs() >= pad.right_y.abs() {
        pad.right_y = right_y;
    }
    pad
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_sync_motion_integrates_and_coalesces_same_frame_reads() {
        let t0 = Instant::now();
        let mut m = Motion::default();
        m.add(10.0, -5.0, t0, true);
        m.add(14.0, -7.0, t0 + Duration::from_millis(10), true);
        let first = m.sample_frame(t0 + Duration::from_millis(33), 1.0, false);
        assert!(first[0] > 0.16 && first[1] > 0.16);
        // Same-frame query (< 4 ms later) sees identical stick deflection.
        let same_frame = m.sample_frame(t0 + Duration::from_millis(34), 1.0, false);
        assert_eq!(same_frame, first);
        // Stopping cleanly returns to zero after one decay bridge frame.
        let _bridge = m.sample_frame(t0 + Duration::from_millis(66), 1.0, false);
        let stopped = m.sample_frame(t0 + Duration::from_millis(100), 1.0, false);
        assert_eq!(stopped, [0.0, 0.0]);
    }
}
