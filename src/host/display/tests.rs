//! Tests for the scanout seam and, where the features allow it, for a whole
//! machine drawing a picture.

use super::*;

// ---------------------------------------------------------------------------
// Surfaces
// ---------------------------------------------------------------------------

#[test]
fn a_pixel_survives_every_format() {
    for format in [
        PixelFormat::RGBA8888,
        PixelFormat::BGRA8888,
        PixelFormat::RGB888,
    ] {
        let mut surface = Surface::new(format, 3, 2);
        surface.put(2, 1, [0x12, 0x34, 0x56]);
        assert_eq!(
            surface.get(2, 1),
            Some([0x12, 0x34, 0x56]),
            "{format} lost a pixel"
        );
        assert_eq!(surface.get(0, 0), Some([0, 0, 0]), "{format} smeared");
        assert_eq!(surface.stride(), 3 * format.bytes_per_pixel());
        assert_eq!(surface.len(), surface.stride() * 2);
    }
}

#[test]
fn the_byte_order_is_the_one_the_name_promises() {
    let mut rgba = Surface::new(PixelFormat::RGBA8888, 1, 1);
    rgba.put(0, 0, [1, 2, 3]);
    assert_eq!(rgba.pixels(), &[1, 2, 3, 0xff]);

    let mut bgra = Surface::new(PixelFormat::BGRA8888, 1, 1);
    bgra.put(0, 0, [1, 2, 3]);
    assert_eq!(bgra.pixels(), &[3, 2, 1, 0xff]);

    let mut rgb = Surface::new(PixelFormat::RGB888, 1, 1);
    rgb.put(0, 0, [1, 2, 3]);
    assert_eq!(rgb.pixels(), &[1, 2, 3]);
}

#[test]
fn a_pixel_outside_the_surface_is_ignored_rather_than_fatal() {
    let mut surface = Surface::new(PixelFormat::RGBA8888, 2, 2);
    surface.put(2, 0, [0xff, 0xff, 0xff]);
    surface.put(0, 2, [0xff, 0xff, 0xff]);
    surface.put(u32::MAX, u32::MAX, [0xff, 0xff, 0xff]);
    assert_eq!(surface.get(9, 9), None);
    assert!(surface.pixels().iter().all(|b| *b == 0));
}

#[test]
fn fill_paints_every_pixel_opaque() {
    let mut surface = Surface::new(PixelFormat::RGBA8888, 4, 4);
    surface.fill([10, 20, 30]);
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(surface.get(x, y), Some([10, 20, 30]));
        }
    }
    assert!(
        surface
            .pixels()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|p| p[3] == 0xff)
    );
}

#[test]
fn reshaping_to_the_same_shape_leaves_the_buffer_alone() {
    let mut surface = Surface::new(PixelFormat::RGBA8888, 8, 8);
    surface.fill([1, 2, 3]);
    let before = surface.as_ptr();
    surface.reshape(PixelFormat::RGBA8888, 8, 8);
    assert_eq!(surface.as_ptr(), before, "a no-op reshape reallocated");
    assert_eq!(surface.get(7, 7), Some([1, 2, 3]));

    surface.reshape(PixelFormat::RGB888, 4, 4);
    assert_eq!(surface.len(), 4 * 4 * 3);
    assert_eq!(surface.format(), PixelFormat::RGB888);
}

#[test]
fn the_frame_hash_follows_the_pixels() {
    let mut a = Surface::new(PixelFormat::RGBA8888, 4, 4);
    let b = Surface::new(PixelFormat::RGBA8888, 4, 4);
    assert_eq!(a.hash(), b.hash());
    a.put(3, 3, [0, 0, 1]);
    assert_ne!(a.hash(), b.hash(), "one changed pixel must move the hash");
    // An empty surface still hashes to the FNV offset basis, so "no picture"
    // and "hash not computed" stay distinguishable — same argument as
    // `Machine::state_hash`.
    assert_eq!(
        Surface::new(PixelFormat::RGBA8888, 0, 0).hash(),
        0xcbf2_9ce4_8422_2325
    );
}

#[test]
fn a_row_is_stride_bytes_and_stops_at_the_bottom() {
    let surface = Surface::new(PixelFormat::RGB888, 5, 3);
    assert_eq!(surface.row(2).map(<[u8]>::len), Some(15));
    assert!(surface.row(3).is_none());
}
