//! The rows of the picture frame generation works on (FidelityFX's
//! `generationRect`, "the area of the backbuffer that should be used for frame
//! generation in case only a part of the screen is active (e.g. due to movie
//! bars)"). On unless `LARP_FG_RECT=off`.
//!
//! The title's cutscenes are letterboxed: black bars above and below the
//! picture. Generated over the whole frame, the bars' edges smear. Here two
//! strips of the picture shown, one near each side edge (so no centred
//! subtitle is in them), are read back at each generation; the rows at the
//! top and at the bottom that are black in both strips, as many at each end,
//! are bars. The picture is read with its interface, not the colour before
//! it ([`crate::hudless`]): that one still has the scene under the last rows
//! of the bars, which the title's last draw covers. The rows in use follow
//! only after [`CONSISTENT`] generations saw the same bars. The idea and the
//! hysteresis come from Nova's `fg_rect.rs`.

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

use crate::host::transition;

/// Generations that must see the same bars before the rows in use follow.
const CONSISTENT: u32 = 8;
/// Rows of a bar at most, in percent of the picture's height: a run that
/// reaches it is a dark picture, not a bar.
const SCAN_PERCENT: u32 = 30;
/// The brightest 8-bit channel value of a black texel (the bars are 1).
const BLACK: u32 = 3;
/// Rows a bar has at least.
const LEAST: u32 = 8;
/// Rows of difference between the two bars, and between two detections that
/// are still the same.
const TOLERANCE: u32 = 4;
/// A strip's width in texels: 4-byte texels make the 256-byte row pitch a
/// readback needs.
const STRIP: u32 = 64;
/// Strips read: one near each side edge, where no centred subtitle reaches
/// the bars (the bars are read on the picture with its interface).
const STRIPS: [u32; 2] = [0, 1];

/// The left edge of strip `s` in a picture of `width`.
fn strip_left(s: usize, width: u32) -> u32 {
    if s == 0 { width / 16 } else { width - width / 16 - STRIP }
}
/// Readback buffers in turn: one is read three generations after it was
/// filled, by when the list that filled it has run (a misread one would be
/// outvoted by the hysteresis anyway).
const SLOTS: usize = 4;

/// Rows `top..bottom` of the picture (bottom not included).
type Band = (u32, u32);

/// Whether the rows are looked for (not `LARP_FG_RECT=off`).
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let off = std::env::var("LARP_FG_RECT").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"));
        if off {
            tracing::info!("frame generation: LARP_FG_RECT=off, generated over the whole picture");
        }
        !off
    })
}

/// The bits of a texel of `format` that hold its colour, for the formats a
/// title's picture comes in; `None` for the others (no bars looked for).
fn colour_bits(format: i32) -> Option<u32> {
    match format {
        // R10G10B10A2 (UNORM, UINT).
        24 | 25 => Some(0x3fff_ffff),
        // R8G8B8A8 (UNORM, SRGB, UINT), B8G8R8A8 (UNORM, SRGB), B8G8R8X8.
        28 | 29 | 30 | 87 | 88 | 91 => Some(0x00ff_ffff),
        _ => None,
    }
}

/// Rows of the run of bar rows from the first (or last) row, at most `cap`
/// deep. A run that reaches the cap is no bar, nor is a short one.
fn bar_run(is_bar: impl Fn(u32) -> bool, height: u32, from_end: bool, cap: u32) -> u32 {
    let mut n = 0;
    while n < cap.min(height) && is_bar(if from_end { height - 1 - n } else { n }) {
        n += 1;
    }
    if n >= cap || n < LEAST { 0 } else { n }
}

/// The picture's rows between the bars, if there are two alike.
fn detected(top: u32, bottom: u32, height: u32) -> Option<Band> {
    (top > 0 && bottom > 0 && top.abs_diff(bottom) <= TOLERANCE && top + bottom < height).then_some((top, height - bottom))
}

fn same(a: Option<Band>, b: Option<Band>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => a.0.abs_diff(b.0) <= TOLERANCE && a.1.abs_diff(b.1) <= TOLERANCE,
        _ => false,
    }
}

/// The rows in use, which follow what is detected only after it has been
/// the same for [`CONSISTENT`] generations in a row.
#[derive(Default)]
struct Hysteresis {
    active: Option<Band>,
    candidate: Option<Band>,
    seen: u32,
}

impl Hysteresis {
    /// One generation's detection; whether the rows in use changed.
    fn feed(&mut self, seen: Option<Band>) -> bool {
        if same(seen, self.active) {
            self.seen = 0;
            return false;
        }
        if self.seen > 0 && same(seen, self.candidate) {
            self.seen += 1;
        } else {
            self.candidate = seen;
            self.seen = 1;
        }
        if self.seen >= CONSISTENT {
            self.active = self.candidate;
            self.seen = 0;
            return true;
        }
        false
    }
}

/// A readback buffer of the strips of one generation.
struct Slot {
    buffer: ID3D12Resource,
    size: [u32; 2],
    bits: u32,
    filled: bool,
}

struct Bars {
    slots: [Option<Slot>; SLOTS],
    turn: usize,
    hysteresis: Hysteresis,
    /// Buffers a new size replaced, kept until the lists that name them have run.
    replaced: Vec<(u32, ID3D12Resource)>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Bars {}

static BARS: std::sync::Mutex<Bars> = std::sync::Mutex::new(Bars {
    slots: [None, None, None, None],
    turn: 0,
    hysteresis: Hysteresis { active: None, candidate: None, seen: 0 },
    replaced: Vec::new(),
});

/// Bytes of one strip in a slot: a row of 256 bytes for each row of the picture.
fn strip_bytes(height: u32) -> u64 {
    u64::from(height) * u64::from(STRIP) * 4
}

/// Whether row `row` is black in every strip of `data` (a slot's bytes).
fn black_row(data: &[u8], height: u32, bits: u32, row: u32) -> bool {
    (0..STRIPS.len()).all(|s| {
        let at = s as u64 * strip_bytes(height) + u64::from(row) * u64::from(STRIP) * 4;
        data[at as usize..(at + u64::from(STRIP) * 4) as usize]
            .chunks_exact(4)
            .all(|t| dark(u32::from_le_bytes([t[0], t[1], t[2], t[3]]), bits))
    })
}

/// Whether a texel is black enough for a bar: the title's bars are not
/// exactly 0 but 1 in each 8-bit channel (4 in 10-bit ones).
fn dark(texel: u32, bits: u32) -> bool {
    if bits == 0x3fff_ffff {
        [texel & 0x3ff, (texel >> 10) & 0x3ff, (texel >> 20) & 0x3ff].iter().all(|c| *c <= 4 * BLACK)
    } else {
        [texel & 0xff, (texel >> 8) & 0xff, (texel >> 16) & 0xff].iter().all(|c| *c <= BLACK)
    }
}

/// The area to generate in, `[left, top, width, height]` of a picture of
/// `size`: the rows between the bars the last generations saw, or all of it.
/// Records on `list` the copy of `source` (the colour before the interface,
/// readable by compute shaders) the next generations look at.
pub(crate) fn rect(list: &ID3D12GraphicsCommandList, source: &ID3D12Resource, size: [u32; 2]) -> [i32; 4] {
    let whole = [0, 0, size[0] as i32, size[1] as i32];
    if !on() {
        return whole;
    }
    // SAFETY: a live texture.
    let desc = unsafe { source.GetDesc() };
    let format = desc.Format;
    let Some(bits) = colour_bits(format.0) else {
        return whole;
    };
    if desc.Width != u64::from(size[0]) || desc.Height != size[1] || size[0] < 4 * STRIP || size[1] < 4 * LEAST {
        return whole;
    }
    let Some(host) = crate::host::host() else {
        return whole;
    };
    let mut bars = BARS.lock().unwrap_or_else(|e| e.into_inner());
    let turn = bars.turn;
    bars.turn = (turn + 1) % SLOTS;
    // What this slot was filled with, SLOTS - 1 generations ago.
    let seen = bars.slots[turn].as_ref().filter(|s| s.filled && s.size == size && s.bits == bits).map(|slot| {
        let len = STRIPS.len() * strip_bytes(size[1]) as usize;
        let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: len };
        // SAFETY: a readback buffer of `len` bytes or more, mapped for the read.
        unsafe {
            if slot.buffer.Map(0, Some(&range), Some(&mut data)).is_err() || data.is_null() {
                return None;
            }
            let bytes = std::slice::from_raw_parts(data.cast::<u8>().cast_const(), len);
            let cap = size[1] * SCAN_PERCENT / 100;
            let row = |r| black_row(bytes, size[1], bits, r);
            let (top, bottom) = (bar_run(row, size[1], false, cap), bar_run(row, size[1], true, cap));
            slot.buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            detected(top, bottom, size[1])
        }
    });
    if let Some(seen) = seen
        && bars.hysteresis.feed(seen)
    {
        let (top, bottom) = bars.hysteresis.active.unwrap_or((0, size[1]));
        tracing::info!(top, bottom, ?size, "frame generation: generated between these rows (LARP_FG_RECT)");
    }
    if bars.slots[turn].as_ref().is_none_or(|s| s.size != size || s.bits != bits) {
        let made = readback(&host.device, STRIPS.len() as u64 * strip_bytes(size[1]))
            .map(|buffer| Slot { buffer, size, bits, filled: false });
        if let Some(old) = std::mem::replace(&mut bars.slots[turn], made) {
            bars.replaced.push((0, old.buffer));
        }
    }
    // A replaced buffer may be named by a list not yet run; a few generations later it is not.
    for (age, _) in &mut bars.replaced {
        *age += 1;
    }
    bars.replaced.retain(|(age, _)| *age <= 4 * SLOTS as u32);
    if let Some(slot) = bars.slots[turn].as_mut() {
        copy_strips(list, source, format, size, &slot.buffer);
        slot.filled = true;
    }
    match bars.hysteresis.active {
        Some((top, bottom)) => [0, top as i32, size[0] as i32, (bottom - top) as i32],
        None => whole,
    }
}

/// Puts the rows outside `rect` (the bars) of `picture` into `output` on `list`:
/// FidelityFX writes only inside the area, so the bars would keep what an
/// earlier generation left there (the rows the area had before the bars
/// grew). `picture` is readable by compute shaders and `output` writable by
/// them, and both are left so.
pub(crate) fn copy_bars(
    list: &ID3D12GraphicsCommandList,
    picture: &ID3D12Resource,
    output: &ID3D12Resource,
    rect: [i32; 4],
    size: [u32; 2],
) {
    let (top, below) = (rect[1] as u32, (rect[1] + rect[3]) as u32);
    if top == 0 && below >= size[1] {
        return;
    }
    let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    let copy_from = D3D12_RESOURCE_STATE_COPY_SOURCE;
    let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let copy_to = D3D12_RESOURCE_STATE_COPY_DEST;
    // SAFETY: an open list of ours; both textures are the generation's and live until it ran.
    unsafe {
        list.ResourceBarrier(&[transition(picture, read, copy_from), transition(output, write, copy_to)]);
        for (from, to) in [(0, top), (below, size[1])] {
            if to > from {
                let source = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(picture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let target = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(output),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let rows = D3D12_BOX { left: 0, top: from, front: 0, right: size[0], bottom: to, back: 1 };
                list.CopyTextureRegion(&target, 0, from, 0, &source, Some(&rows));
            }
        }
        list.ResourceBarrier(&[transition(picture, copy_from, read), transition(output, copy_to, write)]);
    }
}

fn readback(device: &ID3D12Device, bytes: u64) -> Option<ID3D12Resource> {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation of a readback buffer.
    let result = unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut made,
        )
    };
    result.ok().and(made)
}

/// Copies the strips of `source` into `buffer` on `list`, leaving `source`
/// readable by compute shaders as it found it.
fn copy_strips(list: &ID3D12GraphicsCommandList, source: &ID3D12Resource, format: DXGI_FORMAT, size: [u32; 2], buffer: &ID3D12Resource) {
    let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
    // SAFETY: an open list of ours; the source is the generation's, live
    // until the list ran, and the buffer stays in its slot (or in `replaced`).
    unsafe {
        list.ResourceBarrier(&[transition(source, read, copy)]);
        for s in 0..STRIPS.len() {
            let left = strip_left(s, size[0]);
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: s as u64 * strip_bytes(size[1]),
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: format,
                            Width: STRIP,
                            Height: size[1],
                            Depth: 1,
                            RowPitch: STRIP * 4,
                        },
                    },
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(source),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let area = D3D12_BOX { left, top: 0, front: 0, right: left + STRIP, bottom: size[1], back: 1 };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&area));
        }
        list.ResourceBarrier(&[transition(source, copy, read)]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bars_need_two_alike_and_not_the_whole_picture() {
        let h = 1440;
        let cap = h * SCAN_PERCENT / 100;
        let bars = |r: u32| !(180..h - 180).contains(&r);
        let (top, bottom) = (bar_run(bars, h, false, cap), bar_run(bars, h, true, cap));
        assert_eq!((top, bottom), (180, 180));
        assert_eq!(detected(top, bottom, h), Some((180, h - 180)));
        // A dark sky at the top alone is no letterbox.
        let sky = |r: u32| r < 200;
        assert_eq!(detected(bar_run(sky, h, false, cap), bar_run(sky, h, true, cap), h), None);
        // A black picture is no bar.
        assert_eq!(bar_run(|_| true, h, false, cap), 0);
        // Nor a thin line.
        assert_eq!(bar_run(|r| r < 3, h, false, cap), 0);
    }

    #[test]
    fn rows_follow_after_consistent_generations() {
        let mut h = Hysteresis::default();
        for _ in 0..CONSISTENT - 1 {
            assert!(!h.feed(Some((180, 1260))));
        }
        assert!(h.feed(Some((181, 1259))));
        assert_eq!(h.active, Some((180, 1260)));
        // One frame without bars changes nothing.
        assert!(!h.feed(None));
        assert!(!h.feed(Some((180, 1260))));
        assert_eq!(h.active, Some((180, 1260)));
    }

    #[test]
    fn bars_one_step_above_black_are_still_black() {
        assert!(dark(0x0001_0101, 0x00ff_ffff));
        assert!(dark(0xff01_0101, 0x00ff_ffff));
        assert!(!dark(0x0001_0a01, 0x00ff_ffff));
        assert!(dark(0x0000_3004, 0x3fff_ffff));
        assert!(!dark(0x0000_4040, 0x3fff_ffff));
    }

    #[test]
    fn black_rows_ignore_alpha_only() {
        let height = 2;
        let mut data = vec![0u8; STRIPS.len() * strip_bytes(height) as usize];
        // Alpha set everywhere: still black.
        for t in data.chunks_exact_mut(4) {
            t[3] = 0xc0;
        }
        assert!(black_row(&data, height, 0x3fff_ffff, 0));
        // One texel of the second strip's second row lit.
        let at = strip_bytes(height) as usize + (STRIP * 4) as usize + 8;
        data[at] = 200;
        assert!(black_row(&data, height, 0x3fff_ffff, 0));
        assert!(!black_row(&data, height, 0x3fff_ffff, 1));
    }
}
