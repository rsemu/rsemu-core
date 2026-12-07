//! By-name device construction — the machine file's entry point into Rust.
//!
//! A `.machine` file names a class (`object cpu "mos6502"`); this is what turns
//! that string into a device. It is also the introspection surface: `rsemu
//! devices` and `rsemu describe` read the same table the resolver validates
//! against, so the documentation cannot drift from the code.
//!
//! # Registration is explicit
//!
//! Classes are added by a `register` function per feature, not by link-time
//! magic. `compcol::factory` is the precedent for the *naming convention* only:
//! it is a compile-time `match` over feature-gated arms with no registration
//! API, whereas a machine assembled at runtime needs a mutable table.
//!
//! ```
//! # use rsemu::core::registry::Registry;
//! let reg = Registry::new();
//! assert!(reg.get("pci.nvme").is_none()); // no device features in this build
//! ```

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::core::device::{Device, DeviceClass};
use crate::core::error::{Error, Result};
use crate::core::props::Props;

/// The set of device classes this build can instantiate.
///
/// Ordered by class name. A `BTreeMap` rather than a hash map because iteration
/// order reaches the user — `rsemu devices` output, and the candidate list in an
/// unknown-class error — and CLAUDE.md forbids hash iteration order anywhere it
/// can be observed.
///
/// `Clone` copies the table, not the classes: an entry is a `&'static`.
#[derive(Debug, Default, Clone)]
pub struct Registry {
    classes: BTreeMap<&'static str, &'static DeviceClass>,
}

impl Registry {
    /// An empty registry.
    pub fn new() -> Registry {
        Registry {
            classes: BTreeMap::new(),
        }
    }

    /// Add a class.
    ///
    /// Registering the same name twice is an error rather than a silent
    /// replacement: two classes claiming one name means two features collided,
    /// and the machine that results would depend on registration order.
    pub fn add(&mut self, class: &'static DeviceClass) -> Result<()> {
        if self.classes.contains_key(class.name) {
            return Err(Error::Config {
                at: class.name.to_string(),
                message: "device class registered twice".to_string(),
            });
        }
        self.classes.insert(class.name, class);
        Ok(())
    }

    /// Look up a class by name.
    pub fn get(&self, name: &str) -> Option<&'static DeviceClass> {
        self.classes.get(name).copied()
    }

    /// Every registered class, in name order.
    pub fn classes(&self) -> impl Iterator<Item = &'static DeviceClass> + '_ {
        self.classes.values().copied()
    }

    /// How many classes are registered.
    pub fn len(&self) -> usize {
        self.classes.len()
    }

    /// Whether nothing is registered.
    pub fn is_empty(&self) -> bool {
        self.classes.is_empty()
    }

    /// Construct a device by class name.
    ///
    /// The device is allocated and its properties validated; nothing observable
    /// happens until `realize` (`ROADMAP.md` §4.4).
    pub fn create(&self, name: &str, props: &Props) -> Result<Box<dyn Device>> {
        let class = self.get(name).ok_or_else(|| self.unknown(name))?;
        (class.construct)(props)
    }

    /// The error for a class this build does not have.
    ///
    /// A machine *is* a feature set, so the overwhelmingly likely cause is a
    /// missing Cargo feature rather than a typo — but a near-miss suggestion
    /// covers the typo without hiding the common case.
    fn unknown(&self, name: &str) -> Error {
        let mut message = String::from("unknown device class `");
        message.push_str(name);
        message.push_str("` (is its feature enabled?)");

        if let Some(near) = self.nearest(name) {
            message.push_str("; did you mean `");
            message.push_str(near);
            message.push_str("`?");
        }
        Error::Config {
            at: String::from("registry"),
            message,
        }
    }

    /// The registered name closest to `name`, if any is close enough.
    ///
    /// Prefix and substring matches first — `nvme` for `pci.nvme` is the shape
    /// people actually get wrong, and an edit distance over a dotted name scores
    /// that badly because the prefix dominates the length.
    fn nearest(&self, name: &str) -> Option<&'static str> {
        // A fragment has to be long enough to mean something before "it
        // occurs in a class name" is evidence. Every string contains the
        // empty one, so `rsemu describe ""` was told it might have meant
        // whichever class sorts first, and `describe e` likewise.
        const FRAGMENT_MIN: usize = 3;
        let mut best: Option<(usize, &'static str)> = None;
        for candidate in self.classes.keys().copied() {
            let score = if candidate == name {
                0
            } else if name.len() >= FRAGMENT_MIN && candidate.contains(name) {
                1
            } else {
                let tail = candidate.rsplit('.').next().unwrap_or(candidate);
                let want = name.rsplit('.').next().unwrap_or(name);
                let d = edit_distance(tail, want);
                // Scale the threshold with the name: one edit in three letters
                // is a different device, four in twenty is a slip.
                if d * 4 <= want.len().max(tail.len()) {
                    d + 1
                } else {
                    continue;
                }
            };
            if best.is_none_or(|(b, _)| score < b) {
                best = Some((score, candidate));
            }
        }
        best.map(|(_, name)| name)
    }
}

/// Levenshtein distance, iterative with a single row.
///
/// Only ever run on a failure path over a handful of short names, so the naive
/// form is the right one — no allocation beyond one row.
fn edit_distance(a: &str, b: &str) -> usize {
    let b_chars: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b_chars.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, cb) in b_chars.iter().enumerate() {
            let cost = usize::from(ca != *cb);
            let next = (row[j + 1] + 1).min(row[j] + 1).min(diagonal + cost);
            diagonal = row[j + 1];
            row[j + 1] = next;
        }
    }
    row[b_chars.len()]
}

#[cfg(test)]
mod tests;
