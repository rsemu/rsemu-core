//! A writer, and a reader for editing, for the flattened device tree (DTB) format.
//!
//! # Source
//!
//! *Devicetree Specification*, release v0.4, chapter 5 ("Flattened Devicetree
//! (DTB) Format") — <https://www.devicetree.org/specifications/>. Everything
//! here is that chapter and nothing else: the header layout of §5.2, the memory
//! reservation block of §5.3, the structure block tokens of §5.4 and the
//! strings block of §5.5. The document is published for exactly this purpose,
//! so no other source was consulted.
//!
//! # Why we generate rather than ship one
//!
//! `docs/platforms/riscv-virt.md` is explicit: the device tree is produced
//! *mechanically from the realized machine graph*, because a topology that
//! cannot describe itself is a topology that is only accidentally right. This
//! module is the encoder half of that.
//!
//! # The format is shared; the generator is not
//!
//! There is one of these and there are two generators, and that split is the
//! design rather than an accident of who wrote what first.
//!
//! Chapter 5 describes a container: a header, a reservation block, a stream of
//! begin/property/end tokens and an interned strings block. Not one byte of it
//! knows what a hart or a GIC is, and every integer in it is big-endian
//! whatever the guest's byte order is (§5.2) — an AArch64 guest reads this
//! blob byte-swapped, as every device tree reader on every architecture always
//! has. So a single encoder serves every board that will ever want one, and
//! this file is it, behind `dev-fdt`.
//!
//! What is emphatically *not* shared is the thing that decides which nodes to
//! write. [`dev::riscv::dt`](crate::dev::riscv::dt) wraps its peripherals in a
//! `/soc` node, numbers interrupts in one cell out of a PLIC's source table
//! and emits `riscv,isa`; [`dev::arm::dt`](crate::dev::arm::dt) puts its
//! peripherals at the root, numbers interrupts in three cells out of a GIC —
//! and *subtracts the base again*, so architectural id 33 is `<0 1 4>` — and
//! emits a `psci` node. Those are two different documents that happen to be
//! encoded the same way, and merging them would produce a generator with an
//! architecture switch in every branch.
//!
//! # Shape of the API
//!
//! An [`FdtWriter`] is a builder with a cursor: [`begin_node`] opens one,
//! [`end_node`] closes it, and property calls in between attach to whichever is
//! open. Nesting errors are caught at [`finish`] rather than by the type
//! system, because the natural way to build a tree from a machine graph is a
//! loop, not a nest of closures.
//!
//! [`begin_node`]: FdtWriter::begin_node
//! [`end_node`]: FdtWriter::end_node
//! [`finish`]: FdtWriter::finish

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::core::error::{Error, Result};

/// `FDT_MAGIC` — the four bytes every DTB starts with (§5.2).
pub const FDT_MAGIC: u32 = 0xd00d_feed;

/// The format version this writer emits (§5.2). Version 17 is the current one
/// and the only one anything modern reads.
pub const FDT_VERSION: u32 = 17;

/// The oldest version whose readers can still parse what we emit (§5.2).
pub const FDT_LAST_COMP_VERSION: u32 = 16;

/// `FDT_BEGIN_NODE` (§5.4.1).
const TOK_BEGIN_NODE: u32 = 0x0000_0001;
/// `FDT_END_NODE` (§5.4.1).
const TOK_END_NODE: u32 = 0x0000_0002;
/// `FDT_PROP` (§5.4.1).
const TOK_PROP: u32 = 0x0000_0003;
/// `FDT_END` (§5.4.1).
const TOK_END: u32 = 0x0000_0009;

/// The header is ten big-endian 32-bit words (§5.2).
const HEADER_LEN: usize = 40;

/// Builds a flattened device tree.
///
/// Every integer in the output is big-endian, which is the format's own byte
/// order and has nothing to do with the guest's (§5.2).
#[derive(Debug, Default)]
pub struct FdtWriter {
    /// The structure block: tokens and inline property data (§5.4).
    structs: Vec<u8>,
    /// The strings block: property names, deduplicated (§5.5).
    strings: Vec<u8>,
    /// Name to offset in `strings`, so a name that appears in forty nodes is
    /// stored once. A `BTreeMap` rather than a hash map because nothing in
    /// rsemu may depend on hash order (`CLAUDE.md`, determinism) — and because
    /// this blob lands in guest memory, so a tree that differed run to run
    /// would make the machine's state hash differ too.
    interned: BTreeMap<String, u32>,
    /// Reserved memory ranges (§5.3).
    reservations: Vec<(u64, u64)>,
    /// How many nodes are open, so `finish` can refuse an unbalanced tree.
    depth: usize,
    /// The `boot_cpuid_phys` header field (§5.2).
    boot_cpu: u32,
}

impl FdtWriter {
    /// An empty tree.
    #[must_use]
    pub fn new() -> FdtWriter {
        FdtWriter::default()
    }

    /// Set the header's `boot_cpuid_phys` — the processor the client program
    /// is entered on. A hart id on one board, an `MPIDR_EL1` affinity on
    /// another; the format does not care which.
    pub fn set_boot_cpu(&mut self, id: u32) {
        self.boot_cpu = id;
    }

    /// Reserve a physical range so the client program leaves it alone (§5.3).
    pub fn reserve(&mut self, address: u64, size: u64) {
        self.reservations.push((address, size));
    }

    /// Open a node. `name` is the full node name including any `@unit-address`.
    ///
    /// The root node's name is the empty string, which is what the
    /// specification says and what every reader expects (§5.4.1).
    pub fn begin_node(&mut self, name: &str) {
        self.structs
            .extend_from_slice(&TOK_BEGIN_NODE.to_be_bytes());
        self.structs.extend_from_slice(name.as_bytes());
        self.structs.push(0);
        pad4(&mut self.structs);
        self.depth += 1;
    }

    /// Close the innermost open node.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] if no node is open. An unbalanced tree is a bug in the
    /// caller, and encoding one produces a DTB that parses into the wrong
    /// shape rather than one that fails to parse — much worse.
    pub fn end_node(&mut self) -> Result<()> {
        if self.depth == 0 {
            return Err(malformed("`end_node` with no node open"));
        }
        self.depth -= 1;
        self.structs.extend_from_slice(&TOK_END_NODE.to_be_bytes());
        Ok(())
    }

    /// A property with an arbitrary byte value (§5.4.1's `FDT_PROP`).
    pub fn prop_bytes(&mut self, name: &str, value: &[u8]) {
        let name_off = self.intern(name);
        self.structs.extend_from_slice(&TOK_PROP.to_be_bytes());
        self.structs
            .extend_from_slice(&(value.len() as u32).to_be_bytes());
        self.structs.extend_from_slice(&name_off.to_be_bytes());
        self.structs.extend_from_slice(value);
        pad4(&mut self.structs);
    }

    /// A property with no value, as `ranges;` and `interrupt-controller;` are.
    pub fn prop_empty(&mut self, name: &str) {
        self.prop_bytes(name, &[]);
    }

    /// A property holding one null-terminated string.
    pub fn prop_str(&mut self, name: &str, value: &str) {
        let mut bytes = Vec::with_capacity(value.len() + 1);
        bytes.extend_from_slice(value.as_bytes());
        bytes.push(0);
        self.prop_bytes(name, &bytes);
    }

    /// A property holding a list of null-terminated strings, as `compatible` is.
    pub fn prop_str_list(&mut self, name: &str, values: &[&str]) {
        let mut bytes = Vec::new();
        for value in values {
            bytes.extend_from_slice(value.as_bytes());
            bytes.push(0);
        }
        self.prop_bytes(name, &bytes);
    }

    /// A property holding one 32-bit cell.
    pub fn prop_u32(&mut self, name: &str, value: u32) {
        self.prop_bytes(name, &value.to_be_bytes());
    }

    /// A property holding a 64-bit value as two cells, high cell first.
    ///
    /// The halves are not a 64-bit big-endian integer by coincidence: they are
    /// two independent cells that happen to concatenate the same way.
    pub fn prop_u64(&mut self, name: &str, value: u64) {
        self.prop_bytes(name, &value.to_be_bytes());
    }

    /// A property holding a list of 32-bit cells.
    pub fn prop_cells(&mut self, name: &str, cells: &[u32]) {
        let mut bytes = Vec::with_capacity(cells.len() * 4);
        for cell in cells {
            bytes.extend_from_slice(&cell.to_be_bytes());
        }
        self.prop_bytes(name, &bytes);
    }

    /// A `reg` property of `(address, size)` pairs in two-cell form.
    ///
    /// Two cells each is what a 64-bit board declares at the root, because its
    /// addresses do not fit in one.
    pub fn prop_reg64(&mut self, pairs: &[(u64, u64)]) {
        let mut cells = Vec::with_capacity(pairs.len() * 4);
        for (addr, size) in pairs {
            cells.push((addr >> 32) as u32);
            cells.push(*addr as u32);
            cells.push((size >> 32) as u32);
            cells.push(*size as u32);
        }
        self.prop_cells("reg", &cells);
    }

    /// Finish the tree and produce the DTB.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] if a node is still open, or if the tree is so large
    /// that its offsets do not fit the header's 32-bit fields.
    pub fn finish(mut self) -> Result<Vec<u8>> {
        if self.depth != 0 {
            return Err(malformed(&format!(
                "{} node(s) left open at the end of the tree",
                self.depth
            )));
        }
        self.structs.extend_from_slice(&TOK_END.to_be_bytes());

        // §5.3: the reservation block is 8-byte aligned and terminated by an
        // all-zero entry. It is written even when empty — a reader looks for
        // the terminator, not for a count.
        let off_mem_rsvmap = HEADER_LEN;
        let mut rsv = Vec::with_capacity((self.reservations.len() + 1) * 16);
        for (address, size) in &self.reservations {
            rsv.extend_from_slice(&address.to_be_bytes());
            rsv.extend_from_slice(&size.to_be_bytes());
        }
        rsv.extend_from_slice(&0u64.to_be_bytes());
        rsv.extend_from_slice(&0u64.to_be_bytes());

        let off_dt_struct = off_mem_rsvmap + rsv.len();
        let off_dt_strings = off_dt_struct + self.structs.len();
        let total = off_dt_strings + self.strings.len();

        let fits = |v: usize| u32::try_from(v).map_err(|_| malformed("tree does not fit in 4 GiB"));

        let mut out = Vec::with_capacity(total);
        for word in [
            FDT_MAGIC,
            fits(total)?,
            fits(off_dt_struct)?,
            fits(off_dt_strings)?,
            fits(off_mem_rsvmap)?,
            FDT_VERSION,
            FDT_LAST_COMP_VERSION,
            self.boot_cpu,
            fits(self.strings.len())?,
            fits(self.structs.len())?,
        ] {
            out.extend_from_slice(&word.to_be_bytes());
        }
        out.extend_from_slice(&rsv);
        out.extend_from_slice(&self.structs);
        out.extend_from_slice(&self.strings);
        Ok(out)
    }

    /// The offset of `name` in the strings block, adding it if new.
    fn intern(&mut self, name: &str) -> u32 {
        if let Some(off) = self.interned.get(name) {
            return *off;
        }
        let off = self.strings.len() as u32;
        self.strings.extend_from_slice(name.as_bytes());
        self.strings.push(0);
        self.interned.insert(name.to_string(), off);
        off
    }
}

/// `FDT_NOP` (§5.4.1): a token a reader skips.
const TOK_NOP: u32 = 0x0000_0004;

/// A device tree read out of a DTB, as a tree of nodes that can be edited and
/// written back.
///
/// The decoder half of this module, for the boards whose tree is *given* —
/// a firmware's hand-off edits a tree that came with the operating system
/// (`/chosen`, `/memory`) rather than generating one. Same chapter of the same
/// specification: §5.2's header, §5.3's reservation block, §5.4's tokens and
/// §5.5's strings. Property order and node order are kept, so a tree read and
/// written back unedited carries the same nodes and properties in the same
/// order (the strings block may be laid out differently: the writer interns in
/// first-use order).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FdtTree {
    /// The root node, whose name is empty.
    pub root: FdtNode,
    /// The reservation block's `(address, size)` entries (§5.3).
    pub reservations: Vec<(u64, u64)>,
    /// The header's `boot_cpuid_phys`.
    pub boot_cpu: u32,
}

/// One node of an [`FdtTree`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FdtNode {
    /// The full name, `@unit-address` included.
    pub name: String,
    /// The properties, in the blob's order.
    pub props: Vec<(String, Vec<u8>)>,
    /// The children, in the blob's order.
    pub children: Vec<FdtNode>,
}

impl FdtNode {
    /// An empty node called `name`.
    #[must_use]
    pub fn new(name: &str) -> FdtNode {
        FdtNode {
            name: name.to_string(),
            ..FdtNode::default()
        }
    }

    /// The value of property `name`, if the node has one.
    #[must_use]
    pub fn prop(&self, name: &str) -> Option<&[u8]> {
        self.props
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_slice())
    }

    /// Property `name` as a string: its bytes up to the first NUL.
    #[must_use]
    pub fn prop_str(&self, name: &str) -> Option<&str> {
        let bytes = self.prop(name)?;
        let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
        core::str::from_utf8(&bytes[..end]).ok()
    }

    /// Property `name` as one big-endian cell.
    #[must_use]
    pub fn prop_u32(&self, name: &str) -> Option<u32> {
        let bytes = self.prop(name)?;
        (bytes.len() == 4).then(|| u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// Set property `name` to `value`, replacing it in place if it exists and
    /// appending it if not.
    pub fn set(&mut self, name: &str, value: &[u8]) {
        match self.props.iter_mut().find(|(n, _)| n == name) {
            Some((_, v)) => *v = value.to_vec(),
            None => self.props.push((name.to_string(), value.to_vec())),
        }
    }

    /// Set property `name` to one NUL-terminated string.
    pub fn set_str(&mut self, name: &str, value: &str) {
        let mut bytes = value.as_bytes().to_vec();
        bytes.push(0);
        self.set(name, &bytes);
    }

    /// Set property `name` to a list of big-endian cells.
    pub fn set_cells(&mut self, name: &str, cells: &[u32]) {
        let bytes: Vec<u8> = cells.iter().flat_map(|c| c.to_be_bytes()).collect();
        self.set(name, &bytes);
    }

    /// Remove property `name`, reporting whether there was one.
    pub fn remove(&mut self, name: &str) -> bool {
        let before = self.props.len();
        self.props.retain(|(n, _)| n != name);
        self.props.len() != before
    }

    /// The child called `name` — matched exactly, or, when `name` has no
    /// `@unit-address`, against the part of a child's name before its `@`.
    #[must_use]
    pub fn child(&self, name: &str) -> Option<&FdtNode> {
        self.children.iter().find(|c| node_matches(&c.name, name))
    }

    /// As [`child`](FdtNode::child), mutably.
    pub fn child_mut(&mut self, name: &str) -> Option<&mut FdtNode> {
        self.children
            .iter_mut()
            .find(|c| node_matches(&c.name, name))
    }

    /// The child called `name`, created empty if there is none.
    pub fn child_or_insert(&mut self, name: &str) -> &mut FdtNode {
        let at = match self
            .children
            .iter()
            .position(|c| node_matches(&c.name, name))
        {
            Some(at) => at,
            None => {
                self.children.push(FdtNode::new(name));
                self.children.len() - 1
            }
        };
        &mut self.children[at]
    }
}

/// Whether a node called `actual` is what a path component `wanted` names.
fn node_matches(actual: &str, wanted: &str) -> bool {
    actual == wanted || (!wanted.contains('@') && actual.split('@').next() == Some(wanted))
}

impl FdtTree {
    /// Decode a DTB.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] if the magic is wrong, an offset or length points
    /// outside the blob, a token is unknown, or the nesting is unbalanced.
    pub fn parse(dtb: &[u8]) -> Result<FdtTree> {
        let word = |at: usize| -> Result<u32> {
            dtb.get(at..at + 4)
                .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
                .ok_or_else(|| malformed("the blob is truncated"))
        };
        if word(0)? != FDT_MAGIC {
            return Err(malformed("not a flattened device tree: bad magic"));
        }
        let total = (word(4)? as usize).min(dtb.len());
        let off_struct = word(8)? as usize;
        let off_strings = word(12)? as usize;
        let off_rsv = word(16)? as usize;
        let boot_cpu = word(28)?;
        let size_strings = word(32)? as usize;
        let strings = dtb
            .get(off_strings..off_strings.saturating_add(size_strings).min(total))
            .ok_or_else(|| malformed("the strings block is outside the blob"))?;

        let mut reservations = Vec::new();
        let mut at = off_rsv;
        loop {
            let hi = |o: usize| -> Result<u64> {
                Ok((u64::from(word(o)?) << 32) | u64::from(word(o + 4)?))
            };
            let (address, size) = (hi(at)?, hi(at + 8)?);
            if address == 0 && size == 0 {
                break;
            }
            reservations.push((address, size));
            at += 16;
        }

        let mut stack: Vec<FdtNode> = Vec::new();
        let mut root = None;
        let mut at = off_struct;
        loop {
            let token = word(at)?;
            at += 4;
            match token {
                TOK_BEGIN_NODE => {
                    let rest = dtb.get(at..total).unwrap_or(&[]);
                    let len = rest
                        .iter()
                        .position(|b| *b == 0)
                        .ok_or_else(|| malformed("an unterminated node name"))?;
                    let name = core::str::from_utf8(&rest[..len])
                        .map_err(|_| malformed("a node name is not UTF-8"))?;
                    stack.push(FdtNode::new(name));
                    at = (at + len + 1 + 3) & !3;
                }
                TOK_END_NODE => {
                    let node = stack
                        .pop()
                        .ok_or_else(|| malformed("an end-node with nothing open"))?;
                    match stack.last_mut() {
                        Some(parent) => parent.children.push(node),
                        None => root = Some(node),
                    }
                }
                TOK_PROP => {
                    let len = word(at)? as usize;
                    let name_off = word(at + 4)? as usize;
                    at += 8;
                    let value = dtb
                        .get(at..at + len)
                        .ok_or_else(|| malformed("a property runs off the blob"))?;
                    let name_bytes = strings
                        .get(name_off..)
                        .ok_or_else(|| malformed("a property name is outside the strings"))?;
                    let end = name_bytes
                        .iter()
                        .position(|b| *b == 0)
                        .ok_or_else(|| malformed("an unterminated property name"))?;
                    let name = core::str::from_utf8(&name_bytes[..end])
                        .map_err(|_| malformed("a property name is not UTF-8"))?;
                    stack
                        .last_mut()
                        .ok_or_else(|| malformed("a property outside every node"))?
                        .props
                        .push((name.to_string(), value.to_vec()));
                    at = (at + len + 3) & !3;
                }
                TOK_NOP => {}
                TOK_END => break,
                other => return Err(malformed(&format!("unknown token {other:#x}"))),
            }
        }
        if !stack.is_empty() {
            return Err(malformed("the structure block ends with nodes open"));
        }
        Ok(FdtTree {
            root: root.ok_or_else(|| malformed("no root node"))?,
            reservations,
            boot_cpu,
        })
    }

    /// The node at `path` (`"/soc/serial@7e201000"`; `"/"` is the root).
    #[must_use]
    pub fn node(&self, path: &str) -> Option<&FdtNode> {
        path.split('/')
            .filter(|c| !c.is_empty())
            .try_fold(&self.root, |node, c| node.child(c))
    }

    /// The node at `path`, mutably.
    pub fn node_mut(&mut self, path: &str) -> Option<&mut FdtNode> {
        path.split('/')
            .filter(|c| !c.is_empty())
            .try_fold(&mut self.root, |node, c| node.child_mut(c))
    }

    /// The node at `path`, creating every missing node on the way.
    pub fn node_or_insert(&mut self, path: &str) -> &mut FdtNode {
        let mut node = &mut self.root;
        for c in path.split('/').filter(|c| !c.is_empty()) {
            node = node.child_or_insert(c);
        }
        node
    }

    /// The path of the node whose `phandle` (or legacy `linux,phandle`) is
    /// `phandle`.
    #[must_use]
    pub fn path_of_phandle(&self, phandle: u32) -> Option<String> {
        fn walk(node: &FdtNode, path: &str, phandle: u32) -> Option<String> {
            if node.prop_u32("phandle") == Some(phandle)
                || node.prop_u32("linux,phandle") == Some(phandle)
            {
                return Some(if path.is_empty() {
                    "/".to_string()
                } else {
                    path.to_string()
                });
            }
            node.children
                .iter()
                .find_map(|c| walk(c, &format!("{path}/{}", c.name), phandle))
        }
        walk(&self.root, "", phandle)
    }

    /// The largest `phandle` (or `linux,phandle`) any node carries, 0 if none.
    #[must_use]
    pub fn max_phandle(&self) -> u32 {
        fn walk(node: &FdtNode) -> u32 {
            let own = node
                .prop_u32("phandle")
                .into_iter()
                .chain(node.prop_u32("linux,phandle"))
                .filter(|p| *p != u32::MAX)
                .max()
                .unwrap_or(0);
            node.children.iter().map(walk).fold(own, u32::max)
        }
        walk(&self.root)
    }

    /// Merge a compiled overlay (a `.dtbo`) into this tree.
    ///
    /// The overlay is a tree of **fragments**: root children with an
    /// `__overlay__` node, each naming its target by `target` (a phandle) or
    /// `target-path`. A fragment whose overlay node was renamed `__dormant__`
    /// — a parameter disabled it — is skipped. In order:
    ///
    /// 1. the overlay's own phandles are moved above this tree's largest, and
    ///    every reference to one of them, which `__local_fixups__` lists by
    ///    node, property and byte offset, moves with it;
    /// 2. every reference to a label of *this* tree, which `__fixups__` lists
    ///    as `path:property:offset` strings under the label's name, is filled
    ///    with the phandle of the node `/__symbols__` names (one is assigned
    ///    if that node has none);
    /// 3. each fragment's `__overlay__` is merged into its target: properties
    ///    replace, child nodes merge by name or are appended;
    /// 4. the overlay's `__symbols__` join this tree's, their paths rewritten
    ///    from `/fragment@N/__overlay__/…` to the target's.
    ///
    /// Source: the Raspberry Pi documentation, *Device Trees, overlays, and
    /// parameters* (§2.2, "Device Tree overlays", and its account of the
    /// `__fixups__`, `__local_fixups__` and `__symbols__` nodes the compiler
    /// emits with `-@`).
    ///
    /// # Errors
    ///
    /// [`Error::Config`] for a fragment with no usable target, a fix-up in
    /// a fragment that is merged naming a label this tree does not define, or
    /// an offset outside its property. The tree is left unchanged on error.
    pub fn apply_overlay(&mut self, overlay: &FdtTree) -> Result<()> {
        self.apply_overlay_with(overlay, |_| {})
    }

    /// [`apply_overlay`](FdtTree::apply_overlay), with `configure` run on the
    /// overlay between resolving it and merging it.
    ///
    /// That is where an overlay's parameters go: by then its phandles are
    /// final and its references to this tree are filled in — an override
    /// that assigns a phandle literal (`"target:0="` followed by `<&label>`)
    /// carries the resolved value — and a fragment it switches off is not
    /// merged. A label this tree lacks is only an error where a merged
    /// fragment uses it: overlays reference labels that only some boards
    /// define, from fragments and overrides a parameter enables on those
    /// boards (the camera overlays' `cam0`, for one).
    ///
    /// # Errors
    ///
    /// As [`apply_overlay`](FdtTree::apply_overlay).
    pub fn apply_overlay_with(
        &mut self,
        overlay: &FdtTree,
        configure: impl FnOnce(&mut FdtTree),
    ) -> Result<()> {
        let mut base = self.clone();
        let mut ov = overlay.clone();

        // 1. Relocate the overlay's phandles above the base's.
        let delta = base.max_phandle();
        fn relocate(node: &mut FdtNode, delta: u32) {
            for key in ["phandle", "linux,phandle"] {
                if let Some(p) = node.prop_u32(key)
                    && p != 0
                    && p != u32::MAX
                {
                    node.set_cells(key, &[p.wrapping_add(delta)]);
                }
            }
            for child in &mut node.children {
                relocate(child, delta);
            }
        }
        relocate(&mut ov.root, delta);
        if let Some(fixups) = ov.node("/__local_fixups__").cloned() {
            fn walk(fix: &FdtNode, path: &str, ov: &mut FdtTree, delta: u32) -> Result<()> {
                for (prop, offsets) in &fix.props {
                    let Some(node) = ov.node_mut(path) else {
                        return Err(malformed(&format!(
                            "overlay: __local_fixups__ names `{path}`, which it lacks"
                        )));
                    };
                    for chunk in offsets.as_chunks::<4>().0 {
                        let at = u32::from_be_bytes(*chunk);
                        add_cell(node, prop, at as usize, delta)?;
                    }
                }
                for child in &fix.children {
                    walk(child, &format!("{path}/{}", child.name), ov, delta)?;
                }
                Ok(())
            }
            walk(&fixups, "", &mut ov, delta)?;
        }

        // 2. Resolve references to the base's labels.
        let mut next = base.max_phandle().max(ov.max_phandle()).wrapping_add(1);
        // Labels the base lacks, and the node each use of one is in.
        let mut unresolved: Vec<(String, String)> = Vec::new();
        if let Some(fixups) = ov.node("/__fixups__").cloned() {
            for (label, refs) in &fixups.props {
                let Some(path) = base
                    .node("/__symbols__")
                    .and_then(|s| s.prop_str(label))
                    .map(ToString::to_string)
                else {
                    for site in refs.split(|b| *b == 0).filter(|s| !s.is_empty()) {
                        let site = String::from_utf8_lossy(site);
                        let node = site.rsplitn(3, ':').nth(2).unwrap_or("").to_string();
                        unresolved.push((label.clone(), node));
                    }
                    continue;
                };
                let Some(target) = base.node_mut(&path) else {
                    return Err(malformed(&format!(
                        "overlay: `{label}` is `{path}`, and the base tree has no such node"
                    )));
                };
                let phandle = match target.prop_u32("phandle") {
                    Some(p) => p,
                    None => {
                        let p = next;
                        target.set_cells("phandle", &[p]);
                        next = next.wrapping_add(1);
                        p
                    }
                };
                for site in refs.split(|b| *b == 0).filter(|s| !s.is_empty()) {
                    let site = String::from_utf8_lossy(site);
                    let mut parts = site.rsplitn(3, ':');
                    let (Some(offset), Some(prop), Some(node_path)) =
                        (parts.next(), parts.next(), parts.next())
                    else {
                        return Err(malformed(&format!("overlay: fix-up `{site}` is malformed")));
                    };
                    let Some(offset) = offset.parse::<usize>().ok() else {
                        return Err(malformed(&format!("overlay: fix-up `{site}` is malformed")));
                    };
                    let Some(node) = ov.node_mut(node_path) else {
                        return Err(malformed(&format!(
                            "overlay: fix-up `{site}` names a node the overlay lacks"
                        )));
                    };
                    set_cell(node, prop, offset, phandle)?;
                }
            }
        }

        // The overlay's parameters, now that it is resolved.
        configure(&mut ov);
        for (label, node) in &unresolved {
            let fragment = node.trim_start_matches('/').split('/').next().unwrap_or("");
            let merged = ov
                .root
                .child(fragment)
                .is_some_and(|f| f.child("__overlay__").is_some());
            if merged {
                return Err(malformed(&format!(
                    "overlay: {node} refers to `{label}`, which the base tree's __symbols__ \
                     does not define"
                )));
            }
        }

        // 3. Merge each fragment into its target.
        let mut targets: Vec<(String, String)> = Vec::new();
        for fragment in &ov.root.children {
            let Some(body) = fragment.child("__overlay__") else {
                continue;
            };
            let target = if let Some(p) = fragment.prop_u32("target") {
                base.path_of_phandle(p).ok_or_else(|| {
                    malformed(&format!(
                        "overlay: {} targets phandle {p:#x}, which no node has",
                        fragment.name
                    ))
                })?
            } else if let Some(path) = fragment.prop_str("target-path") {
                if path.starts_with('/') {
                    path.to_string()
                } else {
                    base.node("/aliases")
                        .and_then(|a| a.prop_str(path))
                        .or_else(|| base.node("/__symbols__").and_then(|s| s.prop_str(path)))
                        .map(ToString::to_string)
                        .ok_or_else(|| {
                            malformed(&format!(
                                "overlay: {} targets `{path}`, which is neither a path nor an \
                                 alias",
                                fragment.name
                            ))
                        })?
                }
            } else {
                return Err(malformed(&format!(
                    "overlay: {} has neither `target` nor `target-path`",
                    fragment.name
                )));
            };
            let Some(node) = base.node_mut(&target) else {
                return Err(malformed(&format!(
                    "overlay: {} targets `{target}`, which the base tree lacks",
                    fragment.name
                )));
            };
            merge(node, body);
            targets.push((format!("/{}/__overlay__", fragment.name), target));
        }

        // 4. The overlay's labels, at their new paths.
        if let Some(symbols) = ov.node("/__symbols__").cloned() {
            for (label, value) in &symbols.props {
                let path = String::from_utf8_lossy(value);
                let path = path.trim_end_matches('\0');
                let moved = targets.iter().find_map(|(from, to)| {
                    let rest = path.strip_prefix(from.as_str())?;
                    (rest.is_empty() || rest.starts_with('/')).then(|| {
                        let to = to.trim_end_matches('/');
                        format!("{to}{rest}")
                    })
                });
                if let Some(moved) = moved {
                    base.node_or_insert("/__symbols__").set_str(label, &moved);
                }
            }
        }
        *self = base;
        Ok(())
    }

    /// Encode the tree as a DTB.
    ///
    /// # Errors
    ///
    /// As [`FdtWriter::finish`].
    pub fn to_dtb(&self) -> Result<Vec<u8>> {
        fn emit(w: &mut FdtWriter, node: &FdtNode) -> Result<()> {
            w.begin_node(&node.name);
            for (name, value) in &node.props {
                w.prop_bytes(name, value);
            }
            for child in &node.children {
                emit(w, child)?;
            }
            w.end_node()
        }
        let mut w = FdtWriter::new();
        w.set_boot_cpu(self.boot_cpu);
        for (address, size) in &self.reservations {
            w.reserve(*address, *size);
        }
        emit(&mut w, &self.root)?;
        w.finish()
    }
}

/// Merge overlay node `from` into `into`: properties replace, children merge
/// by name or are appended, in the overlay's order.
fn merge(into: &mut FdtNode, from: &FdtNode) {
    for (name, value) in &from.props {
        into.set(name, value);
    }
    for child in &from.children {
        match into.child_mut(&child.name) {
            Some(existing) => merge(existing, child),
            None => into.children.push(child.clone()),
        }
    }
}

/// The big-endian cell of `prop` at byte offset `at`, checked.
fn cell_range(node: &FdtNode, prop: &str, at: usize) -> Result<core::ops::Range<usize>> {
    let len = node.prop(prop).map_or(0, <[u8]>::len);
    match at.checked_add(4) {
        Some(end) if end <= len => Ok(at..end),
        _ => Err(malformed(&format!(
            "overlay: a fix-up at byte {at} of `{prop}` in `{}` is outside it",
            node.name
        ))),
    }
}

/// Write `value` into the cell of `prop` at byte offset `at`.
fn set_cell(node: &mut FdtNode, prop: &str, at: usize, value: u32) -> Result<()> {
    let range = cell_range(node, prop, at)?;
    let mut bytes = node.prop(prop).map(<[u8]>::to_vec).unwrap_or_default();
    bytes[range].copy_from_slice(&value.to_be_bytes());
    node.set(prop, &bytes);
    Ok(())
}

/// Add `delta` to the cell of `prop` at byte offset `at`.
fn add_cell(node: &mut FdtNode, prop: &str, at: usize, delta: u32) -> Result<()> {
    let range = cell_range(node, prop, at)?;
    let bytes = node.prop(prop).unwrap_or(&[]);
    let old = u32::from_be_bytes([
        bytes[range.start],
        bytes[range.start + 1],
        bytes[range.start + 2],
        bytes[range.start + 3],
    ]);
    set_cell(node, prop, at, old.wrapping_add(delta))
}

/// Pad `bytes` out to a 4-byte boundary with zeros.
///
/// Node names and property data in the structure block are 4-byte aligned
/// (§5.4.1); the tokens themselves then land aligned for free.
fn pad4(bytes: &mut Vec<u8>) {
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
}

/// A tree the writer refuses to encode.
fn malformed(message: &str) -> Error {
    Error::Config {
        at: "device tree".to_string(),
        message: message.to_string(),
    }
}

#[cfg(test)]
mod tests {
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
}
