# Design principles

What rsemu holds itself to, and why. [`CLAUDE.md`](../CLAUDE.md) is the
working rulebook these are enforced from, and [`ROADMAP.md`](https://github.com/rsemu/rsemu/blob/master/ROADMAP.md) §0
has the non-negotiables.

- **Pure Rust, no foreign code.** No C, no FFI, no vendored assembly, no build
  scripts. The default build has an empty `cargo tree` — literally just
  `rsemu`, and CI gates on it — and every dependency is feature-gated. Turning
  *everything* on costs eleven crates, seven of them first-party Karpelès Lab;
  the other four are one transitive chain and [*Built on*](https://github.com/rsemu/rsemu/blob/master/docs/building.md#built-on) names it
  rather than rounding it away.
- **`unsafe` is quarantined.** `unsafe_code = "deny"` crate-wide, and exactly
  **seven** subsystems *may* opt back in with a scoped allow: the RAM
  host-pointer fast path, the JIT code buffer, the raw-syscall accel backend,
  the C and wasm ABIs, `core::sync`'s single-threaded backend, per-CPU execution
  state, and the host signal disposition. **Five of the seven have actually
  needed it** — the RAM fast path and per-CPU execution state still have not.
  Seven is the ceiling and every block carries a `// SAFETY:` comment.
  `CLAUDE.md` records why the seventh was granted, as the worked example of how
  an eighth would have to be argued.
- **Determinism is a mode, not an accident.** Deterministic runs are
  bit-reproducible across hosts and across execution engines, which is what
  makes save states, record/replay, rewind, and the regression suite possible.
- **Time follows the crystals.** A machine is a *forest* of clock domains, one
  tree per oscillator. Within a tree, ratios are exact integers — the NES PPU
  advances exactly 3 dots per CPU cycle, forever, because both descend from one
  crystal, and games depend on that absolutely. Across independent oscillators
  the relationship is bounded rather than exact, because on real hardware it is
  genuinely loose: separate crystals drift, and no correct software can depend
  on their phase. Both paths are integer-only and deterministic.
- **Accuracy is measured.** Every CPU core ships with a published conformance
  suite and a known-failures ledger that only ever shrinks.
- **Generic first.** A device that needs a new mechanism gets it added to the
  core generically. No device type ever appears in a `core::` signature.
- **`no_std` + `alloc` core.** Host I/O, JIT, acceleration and frontends live
  above the `std` line.
- **Multithreaded by design.** Guest CPUs, background JIT compilation and
  device I/O can all run in parallel, through one portability seam, so a device
  is written once. Threading is a *mode*, and the modes differ in what they
  promise: `deterministic` runs the guests on one thread and is
  bit-reproducible, and background work never changes what it computes;
  `parallel` gives every CPU a thread and gives up reproducibility for speed,
  because two guests racing through memory is not a reproducible thing. Asking
  a `parallel` machine for a state hash is an error rather than a number.
- **Runs in the browser.** `wasm32-unknown-unknown` with *and* without threads
  is a CI target from the first commit, and no `mmap`, signals, or host clock
  appear anywhere in the core. wasm has no writable-then-executable memory, so
  it needs a different mechanism from the other two backends, and it has one:
  the **wasm backend** (`ROADMAP.md` §11.4) lowers an IR block to a
  `WebAssembly.Module` rather than to machine code and reaches the same state
  hash as the interpreter on the same guest. **The browser embedder is built**:
  three imports, four exports and forty lines in
  [`web/src/jit.js`](https://github.com/rsemu/rsemu/blob/master/web/src/jit.js), measured at **1.50× the IR interpreter**
  in V8 on an RV64I guest — per basic block, with no chaining and no
  superblocks, which is more than `ROADMAP.md` §11.4 expected.
  [`docs/techniques/wasm-jit.md`](https://github.com/rsemu/rsemu/blob/master/docs/techniques/wasm-jit.md) is the design
  note.
- **One crate, one feature per component.** A NES build links a 6502 and
  nothing else.
