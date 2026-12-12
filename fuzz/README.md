# `rsemu-core` fuzz targets

`cargo-fuzz` targets for `rsemu-core`, moved here from rsemu's own `fuzz/` when
the families split into their own crates.

This is a **separate package, detached from the crate** (`fuzz/Cargo.toml`
carries its own `[workspace]` line), and the crate's `exclude` keeps it out
of the published package: nothing in the crate root builds it, `cargo test`
does not run it, and `libfuzzer-sys` never appears in the crate's dependency
tree. `fuzz/Cargo.toml` says what each target is for; `cargo +nightly fuzz
list` is the list of targets.

| Target            | What it drives                                     | Property |
|---|---|---|
| `machine_parser`  | `machine::lexer` → `machine::parser` → `Diagnostic::render`, plus constant folding | never panics |
| `state_decoder`   | `core::state::StateReader` over arbitrary bytes     | never panics; canonical encoding |
| `state_roundtrip` | `StateWriter` → `StateReader`, structured input     | writer/reader are inverses |
| `record_log`      | `core::record::InputLog` — a recorded session, plus the replay path that reads it | never panics; canonical encoding; a replay cursor always advances |

### `machine_parser`

Bytes become source text (lossily, so every input is a parse rather than a
discard) and go through the front end. The claim being tested is written down
in `src/machine/parser.rs`: nesting is capped at `MAX_DEPTH`, which bounds both
parser recursion *and* the recursion in dropping the tree, so no input can
overflow the stack.

Both branches matter. The error path runs `Diagnostic::render`, which maps a
span back to `file:line:col` and slices the offending line out of the input to
hang a caret under it — byte arithmetic over untrusted text with multi-byte
characters in it, and it runs on every input the happy path rejects. The
success path walks the tree, evaluating every constant expression through
`Expr::eval_rational` and `OscDecl::frequency_hz`, which do exact `i128`
rational arithmetic on literals the input chose.

### `state_decoder`

`core::state` states its own contract: the reader "never panics, never indexes
without a bounds check, never trusts a length field it has not compared against
the bytes actually remaining, and never allocates proportional to a claimed
count". This drives `StateReader::new` over arbitrary bytes, then every
accessor over whatever parsed, then the typed `ChunkReader` decoders over each
chunk payload.

It also asserts the module's **canonical-form** claim: a snapshot has exactly
one valid encoding, so decoding the fuzzer's bytes and re-encoding them must
reproduce them byte for byte. If the reader ever accepts two spellings of one
snapshot, this finds the pair — and a state hash stops being an identity.

### `state_roundtrip`

The differential. A no-panic check is blind to the failure that actually loses
a save state: a field written one way and read back another, which crashes
nothing and produces a subtly wrong machine a million cycles later. Structured
input builds a `MachineShape` and a set of chunks whose payloads are a
fuzzer-chosen sequence of typed values — every integer width signed and
unsigned, bools, byte arrays, strings, sequences — writes the snapshot, reads
it back, and compares structure and values element by element. It also checks
that emitting the same state twice is byte-identical, which is what
`ROADMAP.md` §0's hash-the-state regression method rests on.

Structured input is decoded by hand (`Gen`) rather than through `arbitrary`'s
derive, so a dependency bump cannot silently reinterpret every committed seed.

## Setup (one-time)

```sh
cargo install cargo-fuzz
rustup toolchain install nightly   # cargo-fuzz needs nightly for -Z flags
```

The repo pins stable in `rust-toolchain.toml`, so **every command below needs
an explicit `+nightly`**; the rustup proxy's `+toolchain` overrides the
toolchain file for the whole build.

## Running a target

From the crate root (cargo-fuzz finds `./fuzz` on its own):

```sh
cargo +nightly fuzz build
cargo +nightly fuzz list
mkdir -p /tmp/rsemu-core-corpus/machine_parser
cargo +nightly fuzz run machine_parser \
    /tmp/rsemu-core-corpus/machine_parser fuzz/corpus/machine_parser \
    -- -max_total_time=60
```

Runs pick up `fuzz/corpus/<target>/` by default, and that is the committed
seed corpus: point the writable corpus somewhere else, as above, and pass the
seeds as a second, read-only input. libFuzzer writes new units to the *first*
corpus directory listed.

## The phase-2 gate

```sh
mkdir -p /tmp/rsemu-corpus/machine_parser
cargo +nightly fuzz run machine_parser \
    /tmp/rsemu-corpus/machine_parser fuzz/corpus/machine_parser \
    -- -max_total_time=3600 -timeout=10 -print_final_stats=1
```

The gate is met when that exits 0: **zero crashes and zero timeouts** over one
CPU-hour, starting from the committed seeds. `-timeout=10` makes "timeout"
mean something — without it libFuzzer's default is 1200 s per input, which no
run would ever reach. `-print_final_stats=1` prints the execution count to
record alongside the result; a run that managed only a few thousand executions
has not tested anything, however green it looks.

Anything the run finds lands in `fuzz/artifacts/machine_parser/`.

## Seed corpora

Seeds are hand-written, not fuzzer output.

`corpus/machine_parser/` — valid `.machine` files, one deliberately invalid:

| File | Why |
|---|---|
| `nes.machine` | `ROADMAP.md` §5's worked example, verbatim: the language's acceptance test |
| `minimal.machine` | the smallest legal file |
| `templated.machine` | the phase-2 fixture: `include`, `template`, indexed instantiation, `param` |
| `heterogeneous.machine` | two CPU classes, two spaces, one shared RAM region, differing endianness |
| `expressions.machine` | every literal form, radix, size/duration suffix and operator |
| `comments.machine` | comments in every position, optional separators |
| `deep.machine` | nesting, well inside `MAX_DEPTH`, for the mutator to push past it |
| `errors.machine` | **invalid on purpose** — seeds the diagnostic renderer, with multi-byte characters where a caret placed by byte offset would go wrong |

`corpus/state_decoder/` — snapshots written by `StateWriter` (so they are valid
by construction), plus four malformed derivatives:

| File | Why |
|---|---|
| `empty.snap` | the smallest legal snapshot: empty shape, no chunks |
| `one-chunk.snap` | the `core::state` doc example |
| `nes-shaped.snap` | five devices, three regions, features, arches, chunks using every typed encoder, including a scheduler chunk (§4.5: the scheduler is architectural state) |
| `unicode.snap` | multi-byte and empty strings in every string position |
| `bad-magic.snap`, `truncated-header.snap`, `truncated-chunks.snap`, `trailing.snap` | the four rejection paths, so the mutator starts from them |

`corpus/state_roundtrip/` — inputs to that target's own `Gen` decoder, not
snapshots: `empty`, `widths` (every integer width at its extremes),
`nes-shaped`, `unicode`, and `short-truncated` — five bytes that run the
generator off the end of its input, which is where the harness's first version
had its own out-of-bounds bug.

## Triaging a crash

`cargo fuzz` writes the failing input to `fuzz/artifacts/<target>/crash-<sha>`
and prints the reproduce command. Then:

```sh
cargo +nightly fuzz run  <target> fuzz/artifacts/<target>/crash-<sha>   # reproduce
cargo +nightly fuzz tmin <target> fuzz/artifacts/<target>/crash-<sha>   # minimize
cargo +nightly fuzz fmt  <target> fuzz/artifacts/<target>/crash-<sha>   # show the decoded input
```

`fmt` is the useful one for `state_roundtrip`, whose input is structured: it
prints the `Debug` of what the harness decoded rather than the raw bytes.

Then, in order:

1. **Decide whose bug it is.** A panic inside `rsemu` is a finding. A panic
   inside a `fuzz_targets/` frame is a harness bug — the input decoder running
   off the end of a short input is the classic one — and fixing the harness is
   not fixing the crash. A panic inside a **dependency** is the third case, and
   it is the awkward one: rsemu cannot fix it. Write it down — in
   `docs/upstream/` as a specification somebody can carry across, and under
   "Known upstream crashes" below — then find the narrowest gate in the
   *harness* that keeps the rest of the target running. A drift detector that
   is expected to be red detects nothing, which is exactly the trap this job
   fell into for a week.
   One harness bug has its own shape and is worth recognising on sight,
   because it is **intermittent**: an assertion about a *literal the harness
   made up*. `state_decoder` asserted that no chunk was named
   `/definitely/not/here`. libFuzzer traces comparison operands, `find`
   compares that literal against every chunk path, and the `CMP` mutator
   (`MS: 1 CMP- DE: "/definitely/not/here"-` in the log) pastes it into the
   input — which then holds a well-formed chunk of exactly that name. Whether
   a thirty-second smoke gets that far is luck, so the scheduled run was red
   one day in three with identical code. A sentinel a harness asserts on has
   to be *derived from the input* so that it cannot be in it; a constant is
   only a matter of time. `corpus/state_decoder/sentinel-path.snap` is the
   input that did it.
2. **Turn it into a unit test** in the module that owns the code, beside the
   rest of its tests (`CLAUDE.md`, Testing). The fuzz corpus is not a
   regression suite; a `#[test]` is.
3. **Commit the minimised input** as a corpus seed, so the mutator keeps that
   region of the input space warm.
