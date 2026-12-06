use super::*;

/// A minimal reader, so the tests check the bytes against the format
/// rather than against the writer's own idea of them.
fn header(dtb: &[u8]) -> [u32; 10] {
    let mut out = [0u32; 10];
    for (i, slot) in out.iter_mut().enumerate() {
        let at = i * 4;
        *slot = u32::from_be_bytes([dtb[at], dtb[at + 1], dtb[at + 2], dtb[at + 3]]);
    }
    out
}

#[test]
fn an_empty_root_is_a_valid_tree() {
    let mut w = FdtWriter::new();
    w.begin_node("");
    w.end_node().unwrap();
    let dtb = w.finish().unwrap();

    let h = header(&dtb);
    assert_eq!(h[0], FDT_MAGIC);
    assert_eq!(h[1] as usize, dtb.len(), "totalsize covers the whole blob");
    assert_eq!(h[5], FDT_VERSION);
    assert_eq!(h[6], FDT_LAST_COMP_VERSION);
    // The struct block is FDT_BEGIN_NODE, a padded empty name,
    // FDT_END_NODE, FDT_END: four words.
    assert_eq!(h[9], 16);
    // And an empty reservation block is still its terminator.
    assert_eq!(h[4] as usize, HEADER_LEN);
    assert_eq!(h[2] as usize, HEADER_LEN + 16);
}

#[test]
fn a_property_name_appears_once_however_many_nodes_use_it() {
    // The strings block is the reason the format is compact at all, and a
    // writer that forgot to intern would still produce a readable tree —
    // so this has to be asserted rather than assumed.
    let mut w = FdtWriter::new();
    w.begin_node("");
    for name in ["a@0", "b@1", "c@2"] {
        w.begin_node(name);
        w.prop_str("compatible", "test");
        w.end_node().unwrap();
    }
    w.end_node().unwrap();
    let dtb = w.finish().unwrap();
    let h = header(&dtb);
    assert_eq!(h[8], "compatible".len() as u32 + 1);
}

#[test]
fn an_unbalanced_tree_is_refused_rather_than_encoded() {
    let mut w = FdtWriter::new();
    w.begin_node("");
    let e = w.finish().unwrap_err().to_string();
    assert!(e.contains("open"), "{e}");

    let mut w = FdtWriter::new();
    assert!(w.end_node().is_err(), "nothing is open");
}

#[test]
fn reservations_are_written_with_their_terminator() {
    let mut w = FdtWriter::new();
    w.reserve(0x8000_0000, 0x1000);
    w.begin_node("");
    w.end_node().unwrap();
    let dtb = w.finish().unwrap();
    let h = header(&dtb);
    let at = h[4] as usize;
    assert_eq!(&dtb[at..at + 8], &0x8000_0000u64.to_be_bytes());
    assert_eq!(&dtb[at + 8..at + 16], &0x1000u64.to_be_bytes());
    assert_eq!(&dtb[at + 16..at + 32], &[0u8; 16], "the terminator");
    assert_eq!(h[2] as usize, at + 32, "and the struct block follows it");
}

#[test]
fn cells_and_reg_pairs_are_big_endian_whatever_the_guest_is() {
    let mut w = FdtWriter::new();
    w.begin_node("");
    w.prop_reg64(&[(0x1000_0000, 0x100)]);
    w.end_node().unwrap();
    let dtb = w.finish().unwrap();
    let needle = [
        0u8, 0, 0, 0, 0x10, 0, 0, 0, // address: high cell, then low
        0, 0, 0, 0, 0, 0, 1, 0, // size
    ];
    assert!(
        dtb.windows(needle.len()).any(|w| w == needle),
        "the reg cells are not where the format says"
    );
}

#[test]
fn a_tree_reads_back_edits_and_writes_out_again() {
    let mut w = FdtWriter::new();
    w.set_boot_cpu(3);
    w.reserve(0x1000, 0x2000);
    w.begin_node("");
    w.prop_u32("#address-cells", 1);
    w.begin_node("soc");
    w.begin_node("serial@7e201000");
    w.prop_str("status", "disabled");
    w.prop_u32("phandle", 0x1e);
    w.end_node().unwrap();
    w.end_node().unwrap();
    w.begin_node("chosen");
    w.prop_str("bootargs", "quiet");
    w.end_node().unwrap();
    w.end_node().unwrap();
    let dtb = w.finish().unwrap();

    let mut tree = FdtTree::parse(&dtb).unwrap();
    assert_eq!(tree.boot_cpu, 3);
    assert_eq!(tree.reservations, [(0x1000, 0x2000)]);
    assert_eq!(
        tree.to_dtb().unwrap(),
        dtb,
        "an unedited tree is the same bytes"
    );
    assert_eq!(
        tree.path_of_phandle(0x1e).as_deref(),
        Some("/soc/serial@7e201000")
    );
    let serial = tree
        .node_mut("/soc/serial")
        .expect("found without its unit address");
    serial.set_str("status", "okay");
    tree.node_or_insert("/memory@0")
        .set_cells("reg", &[0, 0x1c00_0000]);
    assert!(tree.node_mut("/chosen").unwrap().remove("bootargs"));

    let again = FdtTree::parse(&tree.to_dtb().unwrap()).unwrap();
    assert_eq!(
        again
            .node("/soc/serial@7e201000")
            .unwrap()
            .prop_str("status"),
        Some("okay")
    );
    assert_eq!(
        again.node("/memory@0").unwrap().prop("reg"),
        Some(&[0, 0, 0, 0, 0x1c, 0, 0, 0][..])
    );
    assert!(again.node("/chosen").unwrap().prop("bootargs").is_none());
    assert!(FdtTree::parse(b"not a tree at all, clearly").is_err());
}

#[test]
fn the_output_is_byte_identical_across_runs() {
    let build = || {
        let mut w = FdtWriter::new();
        w.begin_node("");
        w.prop_u32("#address-cells", 2);
        w.prop_u32("#size-cells", 2);
        w.begin_node("soc");
        w.prop_str_list("compatible", &["simple-bus"]);
        w.prop_empty("ranges");
        w.end_node().unwrap();
        w.end_node().unwrap();
        w.finish().unwrap()
    };
    assert_eq!(build(), build());
}

/// A base tree with a disabled SPI controller labelled `spi0`.
fn overlay_base() -> FdtTree {
    let mut w = FdtWriter::new();
    w.begin_node("");
    w.begin_node("soc");
    w.begin_node("spi@7e204000");
    w.prop_str("status", "disabled");
    w.prop_u32("phandle", 5);
    w.end_node().unwrap();
    w.end_node().unwrap();
    w.begin_node("__symbols__");
    w.prop_str("spi0", "/soc/spi@7e204000");
    w.end_node().unwrap();
    w.end_node().unwrap();
    FdtTree::parse(&w.finish().unwrap()).unwrap()
}

/// What `dtc -@` makes of an overlay that enables `&spi0`, adds a child
/// with a label of its own, and points a second fragment's node at it.
fn overlay_blob() -> FdtTree {
    let mut w = FdtWriter::new();
    w.begin_node("");
    w.begin_node("fragment@0");
    w.prop_u32("target", 0xffff_ffff);
    w.begin_node("__overlay__");
    w.prop_str("status", "okay");
    w.begin_node("dev@0");
    w.prop_str("compatible", "rsemu,test");
    w.prop_u32("phandle", 1);
    w.end_node().unwrap();
    w.end_node().unwrap();
    w.end_node().unwrap();
    w.begin_node("fragment@1");
    w.prop_str("target-path", "/");
    w.begin_node("__overlay__");
    w.begin_node("node");
    w.prop_cells("ref", &[7, 1]);
    w.end_node().unwrap();
    w.end_node().unwrap();
    w.end_node().unwrap();
    w.begin_node("__symbols__");
    w.prop_str("mydev", "/fragment@0/__overlay__/dev@0");
    w.end_node().unwrap();
    w.begin_node("__fixups__");
    w.prop_str("spi0", "/fragment@0:target:0");
    w.end_node().unwrap();
    w.begin_node("__local_fixups__");
    w.begin_node("fragment@1");
    w.begin_node("__overlay__");
    w.begin_node("node");
    w.prop_cells("ref", &[4]);
    w.end_node().unwrap();
    w.end_node().unwrap();
    w.end_node().unwrap();
    w.end_node().unwrap();
    w.end_node().unwrap();
    FdtTree::parse(&w.finish().unwrap()).unwrap()
}

#[test]
fn an_overlay_merges_relocates_and_resolves_its_fixups() {
    let mut tree = overlay_base();
    tree.apply_overlay(&overlay_blob()).unwrap();
    let spi = tree.node("/soc/spi@7e204000").unwrap();
    assert_eq!(
        spi.prop_str("status"),
        Some("okay"),
        "the property replaced"
    );
    let dev = tree.node("/soc/spi@7e204000/dev@0").unwrap();
    assert_eq!(dev.prop_u32("phandle"), Some(6), "moved above the base's 5");
    assert_eq!(
        tree.node("/node").unwrap().prop("ref"),
        Some(&[0, 0, 0, 7, 0, 0, 0, 6][..]),
        "the local reference moved with it, the other cell did not"
    );
    assert_eq!(
        tree.node("/__symbols__").unwrap().prop_str("mydev"),
        Some("/soc/spi@7e204000/dev@0")
    );
    // And it still encodes.
    FdtTree::parse(&tree.to_dtb().unwrap()).unwrap();
}

#[test]
fn an_overlay_naming_an_unknown_label_changes_nothing() {
    let mut tree = overlay_base();
    tree.node_mut("/__symbols__").unwrap().remove("spi0");
    let before = tree.clone();
    let e = tree.apply_overlay(&overlay_blob()).unwrap_err().to_string();
    assert!(e.contains("`spi0`"), "{e}");
    assert_eq!(tree, before);
    // A fragment switched off while configuring is not merged, and the
    // label only it used is no longer missing.
    let mut tree = before.clone();
    tree.apply_overlay_with(&overlay_blob(), |ov| {
        let frag = ov.node_mut("/fragment@0").unwrap();
        frag.children[0].name = String::from("__dormant__");
    })
    .unwrap();
    assert_eq!(
        tree.node("/soc/spi@7e204000").unwrap().prop_str("status"),
        Some("disabled")
    );
    assert!(tree.node("/node").is_some(), "the other fragment merged");
}
