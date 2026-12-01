//! P.4 harness for device method 0x1c8 (graphics programs), over a dump made with
//! `VICTORY_NATIVE_PSO_DUMP`. See `docs/royale/p4-1c8-format.md` for the layout.
//!
//! cargo run --release -p victory-shader --example p4_gfx -- DUMP_DIR [--ok FILE] [-v]
//! cargo run --release -p victory-shader --example p4_gfx -- DUMP_DIR --fields [--primitive] [--at OFFSET]
//! cargo run --release -p victory-shader --example p4_gfx -- DUMP_DIR --heaps
//! cargo run --release -p victory-shader --example p4_gfx -- DUMP_DIR --state
//! cargo run --release -p victory-shader --example p4_gfx -- DUMP_DIR --probe RUN_LOG
//!
//! Without `--fields`: every 0x1c8 description of the dump taken apart into its stages
//! (`victory_shader::native::graphics_stages`), each put in a container
//! (`victory_shader::emit::graphics_container`) and translated (`emit::translate`), as the layer
//! will. Prints how many rebuild and translate, and the reasons of the others, most first.
//! `--ok FILE`: the directory names of the pipelines all of whose stages translate, one a line.
//! The host, as `p4_fspx`: an AMD RDNA card with waves of 32 and 64; `K_HOST=generic` none.
//!
//! `--fields`: checks where the pipeline header (words 1, 2) holds the registers the translator
//! needs, against what the programs' own code does, over every vertex + pixel shader pipeline of
//! the dump. A field counts as found only where it agrees with the code in every pipeline; the
//! ones that do not are printed, so each can be explained or the field left unknown.
//!
//! The code facts come from the translator's own decoder (`victory_shader::gfx10::decode`), which
//! follows the program's control flow and so never reads the data after its end as instructions.
//! The instruction fields used are AMD's public GFX10 ISA: an export's target is bits 4-9 of its
//! first dword (0-7 colour targets, 8 depth, 9 null, 12-15 positions, 20 primitive, 32-63
//! parameters), an interpolation's attribute bits 10-15 of a `VINTRP` dword.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use victory_shader::gfx10::{self, Encoding};

/// The flags of the title's root signature, from the dump's `rts0.bin` (a DXBC container with an
/// `RTS0` part, or the bare part: version, parameter count and offset, static sampler count and
/// offset, then the flags), where the dump has it (`dump_native` writes it since this step).
fn root_flags(dir: &Path) -> Option<u32> {
    let b = std::fs::read(dir.join("rts0.bin")).ok()?;
    let at = |b: &[u8], o: usize| Some(u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?));
    let part: &[u8] = if b.starts_with(b"DXBC") {
        (0..at(&b, 28)? as usize).find_map(|k| {
            let off = at(&b, 32 + 4 * k)? as usize;
            (b.get(off..off + 4)? == b"RTS0")
                .then(|| b.get(off + 8..off + 8 + at(&b, off + 4)? as usize))
                .flatten()
        })?
    } else {
        &b
    };
    at(part, 20)
}

/// The dumped piece of description word `word` in `dir` (`w<word>_<size>.bin`), if there is one.
fn piece(dir: &Path, word: usize) -> Option<Vec<u8>> {
    let prefix = format!("w{word}_");
    std::fs::read_dir(dir).ok()?.flatten().find_map(|e| {
        let name = e.file_name().into_string().ok()?;
        name.starts_with(&prefix)
            .then(|| std::fs::read(e.path()).ok())
            .flatten()
    })
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

/// What a program's code does, as far as the header's registers say it too.
#[derive(Default, Debug)]
struct Facts {
    /// Export targets (bits 4-9 of each `exp`).
    exports: BTreeSet<u32>,
    /// The channels (`exp` EN, bits 0-3) written to `pos1` and `pos2` (bits 4-7).
    distances: u32,
    /// Export targets written compressed (`exp ... compr`, bit 10: two 16-bit values a channel).
    compressed: BTreeSet<u32>,
    /// Attributes read by `VINTRP` instructions.
    attrs: BTreeSet<u32>,
    /// Attributes read by `v_interp_mov_f32` (a vertex's value, not interpolated).
    moved: BTreeSet<u32>,
    /// Attributes interpolated (`v_interp_p1`/`p2`, 32 or 16 bits).
    interpolated: BTreeSet<u32>,
    /// Attributes interpolated in 16 bits (`v_interp_*_f16`, VOP3).
    half: BTreeSet<u32>,
    /// Lane-mask instructions of 32 and 64 bits (`native::lane_mask_width`): the wave's size.
    exec32: usize,
    exec64: usize,
    /// One past the highest VGPR any instruction names (decoded as wave64; a VGPR's number does
    /// not depend on the wave size).
    vgprs: u32,
}

impl Facts {
    /// 32 or 64 lanes, as the code's lane-mask instructions show; `None` if it has none.
    fn wave(&self) -> Option<u32> {
        match (self.exec32 > 0, self.exec64 > 0) {
            (true, false) => Some(32),
            (false, true) => Some(64),
            _ => None,
        }
    }
}

/// The code of a stage: its code piece cut to the length its metadata gives (`+0x08`, dwords).
fn stage_code(dir: &Path, code_word: usize) -> Option<Vec<u8>> {
    let code = piece(dir, code_word)?;
    let meta = piece(dir, code_word + 2)?;
    let dwords = u32_at(&meta, 8)? as usize;
    (meta.get(0..4) == Some(&2u32.to_le_bytes()[..]) && 4 * dwords <= code.len())
        .then(|| code[..4 * dwords].to_vec())
}

/// One past the highest VGPR in an instruction's decoded operands (read from their `Debug` form:
/// `Vector { reg: R, dwords: D }`, so every operand of every kind of instruction is seen).
fn highest_vgpr(fields: &str) -> u32 {
    let mut top = 0;
    let mut rest = fields;
    while let Some(at) = rest.find("Vector { reg: ") {
        rest = &rest[at + 14..];
        let reg: u32 = rest
            .split(',')
            .next()
            .and_then(|n| n.trim().parse().ok())
            .unwrap_or(0);
        let dwords: u32 = rest
            .split("dwords: ")
            .nth(1)
            .and_then(|d| d.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|n| n.parse().ok())
            .unwrap_or(1);
        top = top.max(reg + dwords);
    }
    top
}

fn facts(code: &[u8]) -> Result<Facts, String> {
    let insts = gfx10::decode(code).map_err(|e| e.to_string())?;
    let mut f = Facts::default();
    for i in &insts {
        f.vgprs = f.vgprs.max(highest_vgpr(&format!("{:?}", i.fields(true))));
        match i.encoding {
            Encoding::Exp => {
                f.exports.insert((i.words[0] >> 4) & 0x3f);
                match (i.words[0] >> 4) & 0x3f {
                    13 => f.distances |= i.words[0] & 0xf,
                    14 => f.distances |= (i.words[0] & 0xf) << 4,
                    _ => {}
                }
                if i.words[0] >> 10 & 1 == 1 {
                    f.compressed.insert((i.words[0] >> 4) & 0x3f);
                }
            }
            Encoding::Vintrp => {
                let attr = (i.words[0] >> 10) & 0x3f;
                f.attrs.insert(attr);
                if i.name() == Some("v_interp_mov_f32") {
                    f.moved.insert(attr);
                } else {
                    f.interpolated.insert(attr);
                }
            }
            // The 16-bit interpolations are VOP3: their attribute is source 0's field (bits 0-8 of
            // the second dword), the attribute in its low 6 bits (as `gfx10::fields` reads it).
            Encoding::Vop3 if i.name().is_some_and(|n| n.starts_with("v_interp_")) => {
                f.attrs.insert(i.words[1] & 0x3f);
                f.interpolated.insert(i.words[1] & 0x3f);
                f.half.insert(i.words[1] & 0x3f);
            }
            _ => match victory_shader::native::lane_mask_width(i) {
                Some(32) => f.exec32 += 1,
                Some(64) => f.exec64 += 1,
                _ => {}
            },
        }
    }
    Ok(f)
}

/// One vertex + pixel shader pipeline of the dump.
struct Pipeline {
    name: String,
    header: Vec<u32>,
    vs: Facts,
    ps: Facts,
}

/// The pipelines of the dump with a pixel shader and, with `primitive`, a primitive shader (its
/// facts in `vs`), otherwise a vertex shader.
fn pipelines(dump: &Path, primitive: bool) -> (Vec<Pipeline>, BTreeMap<String, usize>) {
    let mut out = Vec::new();
    let mut skipped = BTreeMap::new();
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(dump)
        .expect("the dump folder")
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("1c8_"))
        })
        .collect();
    dirs.sort();
    for dir in dirs {
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let (Some(header), Some(vs), Some(ps)) = (
            piece(&dir, 1),
            stage_code(&dir, if primitive { 13 } else { 9 }),
            stage_code(&dir, 5),
        ) else {
            let shape = if primitive { "primitive" } else { "vertex" };
            *skipped
                .entry(format!("not {shape} + pixel shader"))
                .or_default() += 1;
            continue;
        };
        let (vs, ps) = match (facts(&vs), facts(&ps)) {
            (Ok(v), Ok(p)) => (v, p),
            (Err(e), _) | (_, Err(e)) => {
                *skipped.entry(format!("does not decode: {e}")).or_default() += 1;
                continue;
            }
        };
        let header = header
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        out.push(Pipeline {
            name,
            header,
            vs,
            ps,
        });
    }
    (out, skipped)
}

/// A field to look for: its name, what it predicts from the code, and how to read it from a dword.
struct Field {
    name: &'static str,
    /// The value the code says the register's field holds.
    expected: fn(&Pipeline) -> u32,
    /// The field, read from a header dword.
    read: fn(u32) -> u32,
}

fn nibbles_set(v: u32, n: u32) -> u32 {
    (0..n)
        .filter(|k| (v >> (4 * k)) & 0xf != 0)
        .fold(0, |m, k| m | 1 << k)
}

const FIELDS: &[Field] = &[
    // SPI_SHADER_POS_FORMAT: 4 bits a position export; a nibble is 0 where the stage exports none.
    Field {
        name: "SPI_SHADER_POS_FORMAT: positions the VS exports",
        expected: |p| {
            p.vs.exports
                .iter()
                .filter(|&&t| (12..16).contains(&t))
                .fold(0, |m, t| m | 1 << (t - 12))
        },
        read: |v| nibbles_set(v, 4),
    },
    // PA_CL_VS_OUT_CNTL: CLIP_DIST_ENA_0-7 (bits 0-7) and CULL_DIST_ENA_0-7 (8-15); distance k is
    // channel k % 4 of pos1 (k < 4) or pos2, so the distances enabled are the channels exported.
    Field {
        name: "PA_CL_VS_OUT_CNTL: clip | cull distances enabled = pos1/pos2 channels exported",
        expected: |p| p.vs.distances,
        read: |v| (v | v >> 8) & 0xff,
    },
    // SPI_SHADER_COL_FORMAT: 4 bits a colour target; a nibble is 0 where the stage exports none.
    Field {
        name: "SPI_SHADER_COL_FORMAT: colour targets the PS exports",
        expected: |p| {
            p.ps.exports
                .iter()
                .filter(|&&t| t < 8)
                .fold(0, |m, t| m | 1 << t)
        },
        read: |v| nibbles_set(v, 8),
    },
    // SPI_SHADER_COL_FORMAT's formats: 4 to 8 (FP16, UNORM16, SNORM16, UINT16, SINT16 ABGR) are the
    // 16-bit ones, which the PS must export compressed; 1 to 3 and 9 are 32-bit, exported plain.
    Field {
        name: "SPI_SHADER_COL_FORMAT: 16-bit formats (4-8) where the PS exports compressed",
        expected: |p| {
            p.ps.compressed
                .iter()
                .filter(|&&t| t < 8)
                .fold(0, |m, t| m | 1 << t)
        },
        read: |v| {
            (0..8)
                .filter(|k| (4..=8).contains(&(v >> (4 * k) & 0xf)))
                .fold(0, |m, k| m | 1 << k)
        },
    },
    // SPI_PS_IN_CONTROL: NUM_INTERP, bits 0-5: the attributes the PS interpolates.
    Field {
        name: "SPI_PS_IN_CONTROL.NUM_INTERP: PS attributes (highest + 1)",
        expected: |p| p.ps.attrs.iter().next_back().map_or(0, |a| a + 1),
        read: |v| v & 0x3f,
    },
    // SPI_VS_OUT_CONFIG: VS_EXPORT_COUNT, bits 1-5 (parameters - 1), and NO_PC_EXPORT, bit 7.
    Field {
        name: "SPI_VS_OUT_CONFIG: VS parameters (highest + 1, 0 with NO_PC_EXPORT)",
        expected: |p| {
            p.vs.exports
                .iter()
                .filter(|&&t| (32..64).contains(&t))
                .next_back()
                .map_or(0, |t| t - 31)
        },
        read: |v| {
            if v & 0x80 != 0 {
                0
            } else {
                ((v >> 1) & 0x1f) + 1
            }
        },
    },
    // SPI_PS_INPUT_ADDR / _ENA: bits 0-6 the barycentrics (perspective and linear); a PS that
    // interpolates has at least one.
    Field {
        name: "SPI_PS_INPUT_ADDR/ENA: barycentrics (bits 0-6) set exactly when the PS interpolates",
        expected: |p| u32::from(!p.ps.interpolated.is_empty()),
        read: |v| u32::from(v & 0x7f != 0),
    },
    // DB_SHADER_CONTROL: Z_EXPORT_ENABLE, bit 0: the PS exports depth (`exp mrtz`, target 8).
    Field {
        name: "DB_SHADER_CONTROL.Z_EXPORT_ENABLE: the PS exports depth",
        expected: |p| u32::from(p.ps.exports.contains(&8)),
        read: |v| v & 1,
    },
];

/// Each field's best position in the header; with `at`, that position instead (to see where and
/// why a position disagrees).
fn fields(pipes: &[Pipeline], at: Option<usize>) {
    let words = pipes.iter().map(|p| p.header.len()).min().unwrap_or(0);
    println!(
        "{} pipelines; the header has at least {words} dwords",
        pipes.len()
    );
    for field in FIELDS {
        // Every position, by agreement; a position whose dword hardly varies proves nothing.
        let mut best: Vec<(usize, usize, usize)> = (0..words)
            .map(|at| {
                let agree = pipes
                    .iter()
                    .filter(|p| (field.read)(p.header[at]) == (field.expected)(p))
                    .count();
                let distinct = pipes
                    .iter()
                    .map(|p| p.header[at])
                    .collect::<BTreeSet<_>>()
                    .len();
                (agree, distinct, at)
            })
            .filter(|&(_, distinct, _)| distinct > 1)
            .collect();
        best.sort_by(|a, b| b.0.cmp(&a.0));
        if let Some(at) = at {
            let agree = pipes
                .iter()
                .filter(|p| {
                    p.header
                        .get(at / 4)
                        .is_some_and(|&v| (field.read)(v) == (field.expected)(p))
                })
                .count();
            best.insert(0, (agree, 0, at / 4));
        }
        let Some(&(agree, distinct, at)) = best.first() else {
            println!("\n{}: no position varies", field.name);
            continue;
        };
        println!(
            "\n{}: header +{:#05x}, {agree} of {} agree ({distinct} distinct values); next best {}",
            field.name,
            4 * at,
            pipes.len(),
            best.get(1)
                .map_or("none".into(), |b| format!("+{:#05x} with {}", 4 * b.2, b.0))
        );
        // Every other position that agrees as well: a field with few values may agree by chance.
        let ties: Vec<String> = best[1..]
            .iter()
            .filter(|b| b.0 == agree && b.2 != at)
            .map(|b| format!("+{:#05x}", 4 * b.2))
            .collect();
        if !ties.is_empty() {
            println!("  as well at: {}", ties.join(" "));
        }
        let mut wrong: BTreeMap<(u32, u32), Vec<&str>> = BTreeMap::new();
        for p in pipes
            .iter()
            .filter(|p| (field.read)(p.header[at]) != (field.expected)(p))
        {
            wrong
                .entry(((field.read)(p.header[at]), (field.expected)(p)))
                .or_default()
                .push(&p.name);
        }
        for ((read, expected), names) in wrong.iter().take(8) {
            println!(
                "  header says {read:#x}, code says {expected:#x}: {} (e.g. {})",
                names.len(),
                names[0]
            );
        }
    }
}

/// `SPI_PS_INPUT_CNTL_0..31`: one dword a PS input, `FLAT_SHADE` its bit 10. Where the table starts is
/// where, over every pipeline and every input the code reads, bit 10 is set exactly for the inputs
/// read only by `v_interp_mov_f32` (flat) and clear for those interpolated.
fn input_table(pipes: &[Pipeline]) {
    let words = pipes.iter().map(|p| p.header.len()).min().unwrap_or(0);
    let mut best = Vec::new();
    for base in 0..words.saturating_sub(1) {
        let (mut agree, mut checked) = (0usize, 0usize);
        for p in pipes {
            for &a in &p.ps.attrs {
                let Some(&v) = p.header.get(base + a as usize) else {
                    continue;
                };
                let flat = p.ps.moved.contains(&a) && !p.ps.interpolated.contains(&a);
                checked += 1;
                agree += usize::from((v >> 10 & 1 == 1) == flat);
            }
        }
        best.push((agree, checked, base));
    }
    best.sort_by(|a, b| {
        (b.0 * 1000 / b.1.max(1))
            .cmp(&(a.0 * 1000 / a.1.max(1)))
            .then(b.0.cmp(&a.0))
    });
    println!("\nSPI_PS_INPUT_CNTL (FLAT_SHADE, bit 10, against v_interp_mov):");
    for &(agree, checked, base) in best.iter().take(3) {
        println!(
            "  table at +{:#05x}: {agree} of {checked} inputs agree",
            4 * base
        );
    }
    // Its 16-bit mode: which bit of an input's dword is set exactly for the inputs the code
    // interpolates in 16 bits (`v_interp_*_f16`), over every input of the table found above.
    let base = best[0].2;
    let inputs: Vec<(u32, bool)> = pipes
        .iter()
        .flat_map(|p| {
            p.ps.attrs.iter().filter_map(move |&a| {
                Some((*p.header.get(base + a as usize)?, p.ps.half.contains(&a)))
            })
        })
        .collect();
    let half = inputs.iter().filter(|i| i.1).count();
    println!(
        "  its 16-bit mode: {half} of {} inputs are interpolated in 16 bits; bits that agree:",
        inputs.len()
    );
    let mut bits: Vec<(usize, u32)> = (0..32)
        .map(|b| {
            (
                inputs
                    .iter()
                    .filter(|(v, h)| (v >> b & 1 == 1) == *h)
                    .count(),
                b,
            )
        })
        .collect();
    bits.sort_by(|a, b| b.0.cmp(&a.0));
    for (agree, bit) in bits.iter().take(3) {
        println!("    bit {bit}: {agree} of {}", inputs.len());
    }
}

/// The wave size: `SPI_PS_IN_CONTROL.PS_W32_EN` (bit 15 of +0x05c) for the PS, and the bit that
/// agrees best for the VS, against the code's lane-mask instructions.
fn waves(pipes: &[Pipeline]) {
    let words = pipes.iter().map(|p| p.header.len()).min().unwrap_or(0);
    for (stage, f) in [
        (
            "PS",
            (|p: &Pipeline| p.ps.wave()) as fn(&Pipeline) -> Option<u32>,
        ),
        ("VS", |p: &Pipeline| p.vs.wave()),
    ] {
        let known: Vec<(&Pipeline, u32)> =
            pipes.iter().filter_map(|p| f(p).map(|w| (p, w))).collect();
        let mut best = Vec::new();
        for at in 0..words {
            for bit in 0..32 {
                let agree = known
                    .iter()
                    .filter(|(p, w)| (p.header[at] >> bit & 1 == 1) == (*w == 32))
                    .count();
                best.push((agree, at, bit));
            }
        }
        best.sort_by(|a, b| b.0.cmp(&a.0));
        let w32 = known.iter().filter(|k| k.1 == 32).count();
        println!(
            "\n{stage} wave size: {} pipelines show it in their code ({w32} wave32, {} wave64); best bits:",
            known.len(),
            known.len() - w32
        );
        for &(agree, at, bit) in best.iter().take(3) {
            println!(
                "  +{:#05x} bit {bit}: {agree} of {} agree",
                4 * at,
                known.len()
            );
        }
    }
}

/// `SPI_SHADER_PGM_RSRC1_*.VGPRS` (bits 0-5): VGPR granules - 1, 4 VGPRs a granule in wave64, 8 in
/// wave32. A position agrees where the code's highest VGPR fits the granules and the last is needed.
fn rsrc1(pipes: &[Pipeline]) {
    let words = pipes.iter().map(|p| p.header.len()).min().unwrap_or(0);
    for (stage, f) in [
        ("PS", (|p: &Pipeline| &p.ps) as fn(&Pipeline) -> &Facts),
        ("VS", |p: &Pipeline| &p.vs),
    ] {
        let known: Vec<(&Pipeline, u32)> = pipes
            .iter()
            .filter_map(|p| f(p).wave().map(|w| (p, w)))
            .collect();
        let mut best: Vec<(usize, usize)> = (0..words)
            .map(|at| {
                let agree = known
                    .iter()
                    .filter(|(p, wave)| {
                        let g = if *wave == 64 { 4 } else { 8 };
                        let have = ((p.header[at] & 0x3f) + 1) * g;
                        let used = f(p).vgprs.max(1);
                        used <= have && have < used + g
                    })
                    .count();
                (agree, at)
            })
            .collect();
        best.sort_by(|a, b| b.0.cmp(&a.0));
        println!(
            "\n{stage} RSRC1.VGPRS (against the code's highest VGPR, {} pipelines of known wave):",
            known.len()
        );
        for &(agree, at) in best.iter().take(3) {
            // The others: fewer VGPRs than the code names (impossible for the field) or more
            // than its last granule needs (the compiler may give more).
            let (mut short, mut more) = (0, 0);
            for (p, wave) in &known {
                let g = if *wave == 64 { 4 } else { 8 };
                let have = ((p.header[at] & 0x3f) + 1) * g;
                let used = f(p).vgprs.max(1);
                short += usize::from(have < used);
                more += usize::from(have >= used + g);
            }
            println!(
                "  +{:#05x}: {agree} agree; {short} with fewer VGPRs than the code names, {more} with more",
                4 * at
            );
        }
    }
}

/// A scalar register's value as the heap census follows it, from the program's start.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Sv {
    /// The value it had at the start (a user or system SGPR).
    Init(u8),
    Zero,
    /// An index shifted left by 5 (x 32: a view's size) or 4 (x 16: a sampler's).
    Times(u8),
    Other,
}

/// The heap loads of one stage's code: the starting SGPRs used as a 32-bit heap base (the pair
/// (sX, 0)) whose loaded descriptors the code then uses as a view (an image's or buffer's
/// resource, or an 8-dword load: an image descriptor) or as a sampler (an image instruction's
/// sampler), with the index scale each load had (5: x 32, 4: x 16, 0: none or not an index).
#[derive(Default, Debug)]
struct HeapUse {
    views: BTreeSet<u8>,
    samplers: BTreeSet<u8>,
    /// (base SGPR, used as a sampler, the load's index scale).
    scales: Vec<(u8, bool, u8)>,
    /// Loads from a starting SGPR pair (sX, 0) whose descriptors the code does not use in a way
    /// that tells views from samplers.
    unclassified: BTreeSet<u8>,
    /// Each scalar load's base, by its offset: `(x, None)` the pair (sX, 0), a 32-bit address in
    /// sX; `(x, Some(x + 1))` the 64-bit pointer s[x:x+1] as the stage started.
    bases: BTreeMap<usize, (u8, Option<u8>)>,
    /// Loads from the 64-bit pointer s[0:1] as the stage started: (dwords, immediate offset,
    /// whether an SGPR offset is added, the high half masked by `s_bfe_u32 .., 0x80000`).
    table: Vec<(usize, u32, bool, bool)>,
}

fn heap_use(code: &[u8]) -> Option<HeapUse> {
    // In address order: the values are followed straight through the code, as 0x218's scan does.
    let mut insts = gfx10::decode(code).ok()?;
    insts.sort_by_key(|i| i.offset);
    let mut st = [Sv::Other; 106];
    for (i, s) in st.iter_mut().enumerate() {
        *s = Sv::Init(i as u8);
    }
    // Loaded descriptors: (first SGPR, dwords, heap base SGPR, scale).
    let mut loaded: Vec<(usize, usize, u8, u8)> = Vec::new();
    let mut h = HeapUse::default();
    // SGPRs whose value is a starting SGPR masked to 8 bits (a 40-bit address's high half).
    let mut masked: BTreeSet<usize> = BTreeSet::new();
    let mut used = BTreeSet::new();
    let src = |st: &[Sv; 106], r: usize| match r {
        0..=105 => st[r],
        128 => Sv::Zero,
        _ => Sv::Other,
    };
    // The state at each forward branch's target, joined over the branches to it (a value that
    // differs is no longer known), so that an `else` arm does not see what its `then` arm loaded.
    type State = ([Sv; 106], Vec<(usize, usize, u8, u8)>);
    let join = |a: &mut State, b: &State| {
        for (x, y) in a.0.iter_mut().zip(&b.0) {
            if x != y {
                *x = Sv::Other;
            }
        }
        a.1.retain(|l| b.1.contains(l));
    };
    let mut at_target: BTreeMap<usize, State> = BTreeMap::new();
    let mut fell_off = false;
    for inst in &insts {
        if let Some(t) = at_target.remove(&inst.offset) {
            if fell_off {
                (st, loaded) = t;
            } else {
                let mut here = (st, loaded.clone());
                join(&mut here, &t);
                (st, loaded) = here;
            }
        }
        fell_off = false;
        let w = inst.words[0];
        let name = inst.name().unwrap_or("");
        if inst.encoding == Encoding::Sopp && (name == "s_branch" || name.starts_with("s_cbranch"))
        {
            let target = (inst.offset as i64 + 4 + 4 * i64::from(w as u16 as i16)) as usize;
            if target > inst.offset {
                let now = (st, loaded.clone());
                match at_target.get_mut(&target) {
                    Some(t) => join(t, &now),
                    None => {
                        at_target.insert(target, now);
                    }
                }
            }
            fell_off = name == "s_branch";
            continue;
        }
        let sdst = ((w >> 16) & 0x7f) as usize;
        let clobber = |st: &mut [Sv; 106],
                       loaded: &mut Vec<(usize, usize, u8, u8)>,
                       from: usize,
                       n: usize| {
            for r in from..(from + n).min(106) {
                st[r] = Sv::Other;
            }
            loaded.retain(|l| l.0 + l.1 <= from || l.0 >= from + n);
        };
        let use_desc = |h: &mut HeapUse,
                        used: &mut BTreeSet<usize>,
                        loaded: &[(usize, usize, u8, u8)],
                        first: usize,
                        sampler: bool| {
            // A descriptor at the start of a load or 4 dwords into it (an 8-dword load can fetch
            // two samplers, the upper one used as such: `1c8_0000000d92127300` at 0x354).
            if let Some(&(_, _, x, scale)) = loaded
                .iter()
                .find(|l| first >= l.0 && first < l.0 + l.1 && (first - l.0) % 4 == 0)
            {
                if sampler {
                    h.samplers.insert(x)
                } else {
                    h.views.insert(x)
                };
                if std::env::var_os("K_HEAP_DEBUG").is_some() {
                    eprintln!(
                        "heap s{x} {} (scale {scale}) used from s{first}",
                        if sampler { "sampler" } else { "view" }
                    );
                }
                h.scales.push((x, sampler, scale));
                used.insert(first);
            }
        };
        match inst.encoding {
            Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopk => {
                if name == "s_mov_b64" && sdst + 1 < 106 {
                    let a = (w & 0xff) as usize;
                    let (lo, hi) = (src(&st, a), if a < 105 { st[a + 1] } else { Sv::Other });
                    clobber(&mut st, &mut loaded, sdst, 2);
                    (st[sdst], st[sdst + 1]) = (lo, hi);
                    continue;
                }
                let v = match name {
                    "s_mov_b32" => src(&st, (w & 0xff) as usize),
                    // A pointer's high half masked to its 8 address bits (`s_bfe_u32 sH, sH,
                    // 0x80000`): still the stage's starting value as an address.
                    "s_bfe_u32" if inst.words.get(1) == Some(&0x80000) => {
                        masked.insert(sdst);
                        src(&st, (w & 0xff) as usize)
                    }
                    "s_lshl_b32" if (w >> 8) & 0xff == 133 => Sv::Times(5),
                    "s_lshl_b32" if (w >> 8) & 0xff == 132 => Sv::Times(4),
                    // `0 + carry`: a heap address's high half.
                    "s_addc_u32" if matches!(((w & 0xff), (w >> 8) & 0xff), (128, 128)) => Sv::Zero,
                    _ => Sv::Other,
                };
                let wide = name.ends_with("_b64") && !name.starts_with("s_cmp");
                if !name.starts_with("s_cmp") && sdst < 106 {
                    clobber(&mut st, &mut loaded, sdst, if wide { 2 } else { 1 });
                    st[sdst] = v;
                }
            }
            Encoding::Smem => {
                let base = ((w & 0x3f) * 2) as usize;
                let sdata = ((w >> 6) & 0x7f) as usize;
                let n = match name.rsplit_once("dword") {
                    Some((_, "")) => 1,
                    Some((_, k)) => k.trim_start_matches('x').parse().unwrap_or(16),
                    None => 0,
                };
                if name.starts_with("s_buffer_") {
                    use_desc(&mut h, &mut used, &loaded, base, false);
                }
                match (st.get(base), st.get(base + 1)) {
                    (Some(&Sv::Init(x)), Some(&Sv::Zero)) => {
                        h.bases.insert(inst.offset, (x, None));
                    }
                    (Some(&Sv::Init(x)), Some(&Sv::Init(y))) if y == x + 1 => {
                        h.bases.insert(inst.offset, (x, Some(y)));
                        if x == 0 && name.starts_with("s_load_dword") {
                            let d1 = inst.words.get(1).copied().unwrap_or(0);
                            h.table.push((
                                n,
                                d1 & 0x1f_ffff,
                                d1 >> 25 != 125,
                                masked.contains(&(base + 1)),
                            ));
                        }
                    }
                    _ => {}
                }
                let heap = match (st.get(base), st.get(base + 1)) {
                    (Some(&Sv::Init(x)), Some(&Sv::Zero)) if name.starts_with("s_load_dword") => {
                        Some(x)
                    }
                    _ => None,
                };
                let soffset = inst.words.get(1).map_or(usize::MAX, |d| (d >> 25) as usize);
                let scale = match st.get(soffset) {
                    Some(Sv::Times(k)) => *k,
                    _ => 0,
                };
                if n > 0 {
                    clobber(&mut st, &mut loaded, sdata, n);
                }
                // Classified by their use only: eight dwords are an image descriptor or two
                // samplers.
                if let Some(x) = heap {
                    loaded.push((sdata, n, x, scale));
                }
            }
            Encoding::Mimg if inst.words.len() >= 2 => {
                let d = inst.words[1];
                if std::env::var_os("K_HEAP_DEBUG").is_some() {
                    eprintln!(
                        "at {:#x} {name} rsrc s{} samp s{} loaded {:?}",
                        inst.offset,
                        ((d >> 16) & 0x1f) * 4,
                        ((d >> 21) & 0x1f) * 4,
                        loaded
                    );
                }
                use_desc(
                    &mut h,
                    &mut used,
                    &loaded,
                    (((d >> 16) & 0x1f) * 4) as usize,
                    false,
                );
                if name.contains("sample") || name.contains("gather") {
                    use_desc(
                        &mut h,
                        &mut used,
                        &loaded,
                        (((d >> 21) & 0x1f) * 4) as usize,
                        true,
                    );
                }
            }
            Encoding::Mubuf | Encoding::Mtbuf if inst.words.len() >= 2 => {
                use_desc(
                    &mut h,
                    &mut used,
                    &loaded,
                    (((inst.words[1] >> 16) & 0x1f) * 4) as usize,
                    false,
                );
            }
            Encoding::Vop3 | Encoding::Vop1
                if name.starts_with("v_readlane")
                    || name.starts_with("v_readfirstlane")
                    || name.starts_with("v_cmp") =>
            {
                let d = if inst.encoding == Encoding::Vop1 {
                    ((w >> 17) & 0xff) as usize
                } else {
                    (w & 0xff) as usize
                };
                if d < 106 {
                    clobber(&mut st, &mut loaded, d, 2);
                }
            }
            _ => {}
        }
    }
    for &(first, n, x, _) in &loaded {
        if !(first..first + n).any(|r| used.contains(&r)) {
            h.unclassified.insert(x);
        }
    }
    Some(h)
}

/// The user SGPRs a stage's metadata records cover (0x41 records: user-data dword, and SGPRs by
/// root type: a table 1, a root descriptor 2, root constants their descriptor dwords), and the
/// records naming a heap (root types 5 and 6), as (first, end, heap records).
fn record_sgprs(meta: &[u8]) -> (Option<u8>, u8, usize, BTreeSet<u8>) {
    let (mut first, mut end, mut heaps) = (None::<u8>, 0u8, 0);
    let mut covered = BTreeSet::new();
    for e in meta.get(0x10..).unwrap_or(&[]).chunks_exact(32) {
        match e[0] {
            0x41 => {}
            0x42 => continue,
            _ => break,
        }
        let n = match e[5] {
            0 => e[20],
            1 => 2,
            3 => 1,
            5 | 6 => {
                heaps += 1;
                1
            }
            _ => 0,
        };
        if n > 0 {
            first = Some(first.map_or(e[21], |f| f.min(e[21])));
            end = end.max(e[21] + n);
            // Root constants are sized by their descriptor dwords, which can reach past the
            // heaps (as in 0x218, where the translator trims them): only tables, root descriptors
            // and heap records hold their SGPRs for certain.
            if e[5] != 0 {
                covered.extend(e[21]..e[21] + n);
            }
        }
    }
    (first, end, heaps, covered)
}

/// The census of the stages' heap loads (`--heaps`): where in the user SGPRs each stage takes
/// the view and sampler heaps' bases, against its metadata records, and which header dword's
/// bits 1-5 (`SPI_SHADER_PGM_RSRC2.USER_SGPR`) could give the count the heaps end.
fn heaps(dump: &Path) {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(dump)
        .expect("the dump folder")
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("1c8_"))
        })
        .collect();
    dirs.sort();
    // (stage, layout) -> pattern -> (count, example)
    let mut patterns: BTreeMap<(&str, &str), BTreeMap<String, (usize, String)>> = BTreeMap::new();
    let mut scales: BTreeMap<(&str, bool, u8), usize> = BTreeMap::new();
    // (stage, layout) -> [(header dwords, the user SGPR count the heaps imply)]
    let mut rsrc2: BTreeMap<(&str, &str), Vec<(Vec<u32>, u32)>> = BTreeMap::new();
    for dir in &dirs {
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let Some(header) = piece(dir, 1) else {
            continue;
        };
        let header: Vec<u32> = header
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let layout = if piece(dir, 13).is_some() {
            "primitive"
        } else {
            "vertex"
        };
        for (stage, word) in [("VS", 9), ("PS", 5), ("primitive", 13)] {
            let (Some(code), Some(meta)) = (stage_code(dir, word), piece(dir, word + 2)) else {
                continue;
            };
            let Some(h) = heap_use(&code) else { continue };
            let (first, end, heap_records, covered) = record_sgprs(&meta);
            // Bases the records list (tables) are not heaps; those below the first record's SGPR
            // are counted apart (the stage's own system SGPRs).
            let below = |x: &&u8| first.is_some_and(|f| **x < f) || first.is_none() && **x < 8;
            let free = |set: &BTreeSet<u8>| -> BTreeSet<u8> {
                set.iter()
                    .filter(|x| !covered.contains(x) && !below(x))
                    .copied()
                    .collect()
            };
            let low: BTreeSet<u8> = h
                .views
                .iter()
                .chain(&h.samplers)
                .chain(&h.unclassified)
                .filter(|x| !covered.contains(x) && below(x))
                .copied()
                .collect();
            let h = HeapUse {
                views: free(&h.views),
                samplers: free(&h.samplers),
                unclassified: free(&h.unclassified),
                scales: h.scales,
                bases: h.bases,
                table: h.table,
            };
            let rel = |x: &u8| format!("{:+}", i32::from(*x) - i32::from(end));
            let pat = format!(
                "records s{}..s{end}{}; unlisted views at end{}; samplers at end{}{}",
                first.map_or("-".into(), |f| f.to_string()),
                if heap_records > 0 {
                    format!(" ({heap_records} heap records)")
                } else {
                    String::new()
                },
                if h.views.is_empty() {
                    " -".into()
                } else {
                    h.views.iter().map(rel).collect::<Vec<_>>().join(",")
                },
                if h.samplers.is_empty() {
                    " -".into()
                } else {
                    h.samplers.iter().map(rel).collect::<Vec<_>>().join(",")
                },
                if h.unclassified.is_empty() {
                    String::new()
                } else {
                    format!(
                        "; unclassified at end{}",
                        h.unclassified.iter().map(rel).collect::<Vec<_>>().join(",")
                    )
                },
            ) + &if low.is_empty() {
                String::new()
            } else {
                format!("; below the records: {low:?}")
            };
            let e = patterns
                .entry((stage, layout))
                .or_default()
                .entry(pat)
                .or_insert((0, name.clone()));
            e.0 += 1;
            for &(_, sampler, scale) in &h.scales {
                *scales.entry((stage, sampler, scale)).or_default() += 1;
            }
            // `K_RSRC2=<stage>:<hex offset>`: for that stage, each heap base against that dword's
            // USER_SGPR (bits 1-5) and the records' end.
            if let Ok(v) = std::env::var("K_RSRC2")
                && let Some((st, off)) = v.split_once(':')
                && st == stage
                && let Ok(off) = usize::from_str_radix(off, 16)
                && let Some(&r) = header.get(off / 4)
            {
                let u = (r >> 1) & 0x1f;
                let key = format!(
                    "{layout}: USER_SGPR {u} (records end {end}): unlisted views {:?} samplers {:?} unclassified {:?}",
                    h.views, h.samplers, h.unclassified
                );
                let e = patterns
                    .entry(("detail", ""))
                    .or_default()
                    .entry(key)
                    .or_insert((0, name.clone()));
                e.0 += 1;
            }
            // The rule as 0x218's, against USER_SGPR (bits 1-5) of the stage's RSRC2, the dword
            // after its RSRC1: the samplers in s[n-1]; the views in s[n-1] without samplers or
            // s[n-2] with them (a stage may use only the views where both heaps are indexed).
            let rsrc2_at = match (stage, layout) {
                ("VS", _) => Some(0x03c),
                ("PS", _) => Some(0x050),
                _ => std::env::var("K_PRIM_RSRC2")
                    .ok()
                    .and_then(|v| usize::from_str_radix(&v, 16).ok()),
            };
            if let Some(n) = rsrc2_at
                .and_then(|o| header.get(o / 4))
                .map(|r| ((r >> 1) & 0x1f) as u8)
                && !(h.views.is_empty() && h.samplers.is_empty() && h.unclassified.is_empty())
            {
                let (v, s, u) = (&h.views, &h.samplers, &h.unclassified);
                let at =
                    |set: &BTreeSet<u8>, k: u8| set.len() == 1 && set.contains(&n.wrapping_sub(k));
                let class = if !u.is_empty() && !(at(u, 1) || at(u, 2)) {
                    format!("unclassified loads elsewhere: {u:?} (n {n})")
                } else if s.is_empty() && at(v, 1) {
                    "views in s[n-1], no samplers used".into()
                } else if s.is_empty() && at(v, 2) {
                    "views in s[n-2], no samplers used".into()
                } else if v.is_empty() && at(s, 1) {
                    "samplers in s[n-1], no views used".into()
                } else if at(v, 2) && at(s, 1) {
                    "views in s[n-2], samplers in s[n-1]".into()
                } else {
                    format!("other: views {v:?} samplers {s:?} (n {n})")
                };
                let e = patterns
                    .entry((stage, "the rule"))
                    .or_default()
                    .entry(format!("{layout}: {class}"))
                    .or_insert((0, name.clone()));
                e.0 += 1;
                // Against the title's root signature flags (`rts0.bin`): the heaps they index
                // directly take the last user SGPRs, both views in s[n-2] and samplers in s[n-1],
                // one alone s[n-1]; every heap load must be from one of them.
                if let Some(f) = root_flags(dir) {
                    let (fv, fs) = (f & 0x400 != 0, f & 0x800 != 0);
                    let view_at = n.wrapping_sub(if fs { 2 } else { 1 });
                    let ok = (v.is_empty() || fv && v.iter().all(|&x| x == view_at))
                        && (s.is_empty() || fs && s.iter().all(|&x| x == n.wrapping_sub(1)))
                        && u.iter()
                            .all(|&x| fv && x == view_at || fs && x == n.wrapping_sub(1));
                    let verdict = if ok {
                        format!("flags {:#x}: as the rule places them", f & 0xc00)
                    } else {
                        format!(
                            "flags {f:#x}: NOT as the rule places them (views {v:?} samplers {s:?} n {n})"
                        )
                    };
                    let e = patterns
                        .entry((stage, "the flags"))
                        .or_default()
                        .entry(format!("{layout}: {verdict}"))
                        .or_insert((0, name.clone()));
                    e.0 += 1;
                }
            }
            if let Some(&last) = h.views.iter().chain(&h.samplers).max() {
                rsrc2
                    .entry((stage, layout))
                    .or_default()
                    .push((header.clone(), u32::from(last) + 1));
            }
        }
    }
    for ((stage, layout), pats) in &patterns {
        let total: usize = pats.values().map(|p| p.0).sum();
        println!("\n{stage} of {layout} + pixel shader pipelines ({total} stages):");
        let mut v: Vec<_> = pats.iter().collect();
        v.sort_by(|a, b| b.1.0.cmp(&a.1.0));
        for (pat, (n, ex)) in v.iter().take(12) {
            println!("  {n:>6}  {pat}   e.g. {ex}");
        }
        if v.len() > 12 {
            println!("  ... {} more patterns", v.len() - 12);
        }
        if let Some(list) = rsrc2.get(&(*stage, *layout)) {
            let words = list.iter().map(|l| l.0.len()).min().unwrap_or(0);
            let mut best: Vec<(usize, usize)> = (0..words)
                .map(|at| {
                    (
                        list.iter()
                            .filter(|(hd, n)| (hd[at] >> 1) & 0x1f == *n)
                            .count(),
                        at,
                    )
                })
                .collect();
            best.sort_by(|a, b| b.0.cmp(&a.0));
            let ge: Vec<(usize, usize)> = best
                .iter()
                .take(4)
                .map(|&(_, at)| {
                    (
                        list.iter()
                            .filter(|(hd, n)| (hd[at] >> 1) & 0x1f >= *n)
                            .count(),
                        at,
                    )
                })
                .collect();
            println!(
                "  USER_SGPR (bits 1-5) == last heap SGPR + 1, over {} stages with heap loads: {}",
                list.len(),
                best.iter()
                    .zip(&ge)
                    .take(4)
                    .map(|(&(n, at), &(g, _))| format!("+{:#05x} {n} (>= in {g})", 4 * at))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
    // `K_REFUSED=<file>` (written by the default mode): each refusal "an address in an SGPR that
    // is no root parameter", by the base of the load at its offset.
    if let Ok(text) = std::env::var("K_REFUSED")
        .and_then(|f| std::fs::read_to_string(f).map_err(|_| std::env::VarError::NotPresent))
    {
        let mut kinds: BTreeMap<String, (usize, String)> = BTreeMap::new();
        for line in text.lines().filter(|l| l.contains("no root parameter")) {
            let mut it = line.splitn(3, ' ');
            let (Some(name), Some(stage), Some(rest)) = (it.next(), it.next(), it.next()) else {
                continue;
            };
            let Some(off) = rest
                .split("code at 0x")
                .nth(1)
                .and_then(|r| usize::from_str_radix(r.split(':').next()?, 16).ok())
            else {
                continue;
            };
            let dir = dump.join(name);
            let word = if stage == "VS" { 9 } else { 5 };
            let (Some(code), Some(header)) = (stage_code(&dir, word), piece(&dir, 1)) else {
                continue;
            };
            let n = u32_at(&header, if stage == "VS" { 0x03c } else { 0x050 })
                .map_or(0, |r| (r >> 1) & 0x1f) as u8;
            let Some(h) = heap_use(&code) else { continue };
            let kind = match h.bases.get(&off) {
                Some((x, Some(_))) if *x + 2 > n => format!(
                    "{stage}: a 64-bit pointer s[{x}:{}] past the user SGPRs",
                    x + 1
                ),
                Some((0, Some(_))) => format!("{stage}: the 64-bit pointer s[0:1]"),
                Some((x, Some(y))) => format!("{stage}: a 64-bit pointer s[{x}:{y}]"),
                Some((x, None)) if *x + 1 == n => format!("{stage}: a 32-bit address in s[n-1]"),
                Some((x, None)) if *x + 2 == n => format!("{stage}: a 32-bit address in s[n-2]"),
                Some((x, None)) => format!("{stage}: a 32-bit address in s{x} (n {n})"),
                None => format!("{stage}: not a scalar load from a starting SGPR"),
            };
            kinds
                .entry(kind)
                .or_insert((0, format!("{name} at {off:#x}")))
                .0 += 1;
        }
        let mut v: Vec<_> = kinds.into_iter().collect();
        v.sort_by(|a, b| b.1.0.cmp(&a.1.0));
        println!("\nthe refusals \"no root parameter\", by the load at their offset:");
        for (k, (n, ex)) in v {
            println!("  {n:>6}  {k}   e.g. {ex}");
        }
    }
    // The vertex buffer table at s[0:1]: its loads over every VS.
    let mut table: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let mut highest: BTreeMap<u32, usize> = BTreeMap::new();
    for dir in &dirs {
        let Some(code) = stage_code(dir, 9) else {
            continue;
        };
        let Some(h) = heap_use(&code) else { continue };
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        for &(n, off, dynamic, masked) in &h.table {
            let k = format!(
                "{n} dwords, offset {} 16, {}, high half {}",
                if off % 16 == 0 {
                    "a multiple of"
                } else {
                    "NOT a multiple of"
                },
                if dynamic {
                    "an SGPR offset added"
                } else {
                    "a constant offset"
                },
                if masked {
                    "masked to 8 bits"
                } else {
                    "NOT masked"
                }
            );
            table.entry(k).or_insert((0, name.clone())).0 += 1;
        }
        if let Some(m) = h.table.iter().map(|t| t.1 / 16).max() {
            *highest.entry(m).or_default() += 1;
        }
    }
    println!("\nloads from the vertex buffer table s[0:1] (every VS):");
    for (k, (n, ex)) in &table {
        println!("  {n:>6}  {k}   e.g. {ex}");
    }
    println!("  highest entry (offset / 16) a VS loads: {highest:?}");
    println!("\nindex scale of each classified heap load (5: x 32, 4: x 16, 0: none):");
    for ((stage, sampler, scale), n) in &scales {
        println!(
            "  {stage:>9} {} scale {scale}: {n}",
            if *sampler { "sampler" } else { "view   " }
        );
    }
}

/// `SX_MRT_BLEND_OPT` as AMD's public driver (Mesa radeonsi, `si_create_blend_state`) derives it
/// from a target's `CB_BLEND_CONTROL`: per factor which inputs the blend keeps (`BLEND_OPT_*`),
/// the combine function + 1, 6 for a target that does not blend, 0 with dual-source factors.
fn blend_opt(cb: u32) -> u32 {
    if cb >> 30 & 1 == 0 {
        return 6 << 8 | 6 << 24;
    }
    let (sc, comb, dc) = (cb & 31, cb >> 5 & 7, cb >> 8 & 31);
    let (sa, ca, da) = if cb >> 29 & 1 == 1 {
        (cb >> 16 & 31, cb >> 21 & 7, cb >> 24 & 31)
    } else {
        (sc, comb, dc)
    };
    if [sc, dc, sa, da].iter().any(|f| (15..=18).contains(f)) {
        return 0;
    }
    // ZERO, ONE, SRC_COLOR, ONE_MINUS_SRC_COLOR, SRC_ALPHA, ONE_MINUS_SRC_ALPHA, SRC_ALPHA_SATURATE.
    let opt = |f: u32, alpha: bool| match f {
        0 => 0,
        1 => 1,
        2 => {
            if alpha {
                4
            } else {
                2
            }
        }
        3 => {
            if alpha {
                5
            } else {
                3
            }
        }
        4 => 4,
        5 => 5,
        10 => {
            if alpha {
                1
            } else {
                6
            }
        }
        _ => 7,
    };
    let uses_dst = |f: u32| (6..=10).contains(&f);
    let (s1, mut d1, s2, mut d2) = (opt(sc, false), opt(dc, false), opt(sa, true), opt(da, true));
    if uses_dst(sc) {
        d1 = 7;
    }
    if uses_dst(sa) {
        d2 = 7;
    }
    if sc == 10 && [0, 4, 10].contains(&dc) {
        d1 = 6;
    }
    if sa == 10 && [0, 4, 10].contains(&da) {
        d2 = 6;
    }
    s1 | d1 << 4 | (comb + 1) << 8 | s2 << 16 | d2 << 20 | (ca + 1) << 24
}

/// The render state (`--state`): where the header holds the registers a host pipeline needs
/// besides the shaders, and how far the data proves each. Two derivations a driver makes, checked
/// over every target: `SX_MRT_BLEND_OPT` from `CB_BLEND_CONTROL`, and `CB_SHADER_MASK` from the
/// exports' formats (`SPI_SHADER_COL_FORMAT`, each export at its target slot). The others are
/// printed decoded by AMD's public field layout, value by value, for what their shape shows.
fn state(dump: &Path) {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(dump)
        .expect("the dump folder")
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("1c8_"))
        })
        .collect();
    dirs.sort();
    let mut blend = BTreeMap::<(&str, bool), usize>::new();
    let mut mask = BTreeMap::<(&str, String), (usize, String)>::new();
    let mut shapes = BTreeMap::<(&str, &str), BTreeMap<u32, usize>>::new();
    let mut checks = BTreeMap::<(&str, bool), usize>::new();
    for dir in &dirs {
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let (Some(header), true) = (piece(dir, 1), piece(dir, 5).is_some()) else {
            continue;
        };
        let (layout, at) = if piece(dir, 13).is_some() {
            ("primitive", 0x54)
        } else {
            ("vertex", 0)
        };
        let w = |o: usize| u32_at(&header, o + at).unwrap_or(0);
        for t in 0..8 {
            *blend
                .entry((layout, blend_opt(w(0x0d0 + 4 * t)) == w(0x100 + 4 * t)))
                .or_default() += 1;
        }
        // Each export (a non-zero COL_FORMAT nibble, in order) at the next target slot the mask
        // sets, with the channels its format writes (32_R 0x1, 32_GR 0x3, 32_AR 0x9, else 0xf).
        let (col, sm) = (w(0x070), w(0x078));
        let exports: Vec<u32> = (0..8)
            .map(|k| col >> (4 * k) & 0xf)
            .filter(|&f| f != 0)
            .map(|f| match f {
                1 => 1,
                2 => 3,
                3 => 9,
                _ => 0xf,
            })
            .collect();
        let slots: Vec<(u32, u32)> = (0..8)
            .map(|k| (k, sm >> (4 * k) & 0xf))
            .filter(|s| s.1 != 0)
            .collect();
        let kind = if slots.iter().map(|s| s.1).collect::<Vec<_>>() == exports {
            let mrts: Vec<u32> = (0..8).filter(|k| col >> (4 * k) & 0xf != 0).collect();
            if slots.iter().map(|s| s.0).eq(mrts.iter().copied()) {
                "each export at its own slot".to_string()
            } else {
                "exports compacted: export k at the k-th slot the mask sets".to_string()
            }
        } else {
            format!("COL_FORMAT {col:#x}, mask {sm:#x}")
        };
        mask.entry((layout, kind)).or_insert((0, name.clone())).0 += 1;
        // Consistency of the decoded fields with the D3D12 state a pipeline has: one depth clip
        // switch (ZCLIP_NEAR_DISABLE = ZCLIP_FAR_DISABLE), one stencil ref and masks for both
        // faces, depth written only with the test on, a PS that exports depth with the test on.
        let (dc, clip) = (w(0x0b8), w(0x09c));
        for (what, ok) in [
            (
                "PA_CL_CLIP_CNTL: ZCLIP_NEAR_DISABLE == ZCLIP_FAR_DISABLE",
                clip >> 26 & 1 == clip >> 27 & 1,
            ),
            (
                "DB_STENCILREFMASK == DB_STENCILREFMASK_BF",
                w(0x0c0) == w(0x0c4),
            ),
            (
                "DB_DEPTH_CONTROL: Z_WRITE_ENABLE only with Z_ENABLE",
                dc >> 2 & 1 == 0 || dc >> 1 & 1 == 1,
            ),
            (
                "DB_DEPTH_CONTROL: Z_ENABLE where the PS exports depth",
                w(0x068) & 1 == 0 || dc >> 1 & 1 == 1,
            ),
            (
                "PA_SU_SC_MODE_CNTL: POLY_MODE 0 (solid fill)",
                w(0x0a0) >> 3 & 3 == 0,
            ),
        ] {
            *checks.entry((what, ok)).or_default() += 1;
        }
        for (reg, off) in [
            ("+0x07c CB_COLOR_CONTROL?", 0x07c),
            ("+0x09c PA_CL_CLIP_CNTL?", 0x09c),
            ("+0x0a0 PA_SU_SC_MODE_CNTL?", 0x0a0),
            ("+0x0ac PA_SU_POLY_OFFSET_CLAMP?", 0x0ac),
            ("+0x0b0 PA_SU_POLY_OFFSET_SCALE?", 0x0b0),
            ("+0x0b4 PA_SU_POLY_OFFSET_OFFSET?", 0x0b4),
            ("+0x0b8 DB_DEPTH_CONTROL?", 0x0b8),
            ("+0x0bc DB_STENCIL_CONTROL?", 0x0bc),
            ("+0x0c0 DB_STENCILREFMASK?", 0x0c0),
            ("+0x0c4 DB_STENCILREFMASK_BF?", 0x0c4),
            ("+0x0cc CB_TARGET_MASK?", 0x0cc),
            ("+0x128 ?", 0x128),
        ] {
            *shapes
                .entry((layout, reg))
                .or_default()
                .entry(w(off))
                .or_default() += 1;
        }
    }
    println!(
        "SX_MRT_BLEND_OPT (+0x100 + 4 t) derived from CB_BLEND_CONTROL (+0x0d0 + 4 t), every target:"
    );
    for ((layout, ok), n) in &blend {
        println!("  {layout}: {n} {}", if *ok { "agree" } else { "DISAGREE" });
    }
    println!("\nCB_SHADER_MASK (+0x078) against the exports (SPI_SHADER_COL_FORMAT, +0x070):");
    for ((layout, kind), (n, ex)) in &mask {
        println!("  {layout}: {n:>5}  {kind}   e.g. {ex}");
    }
    println!("\nconsistency of the decoded fields:");
    for ((what, ok), n) in &checks {
        println!("  {what}: {n} {}", if *ok { "hold" } else { "DO NOT" });
    }
    println!(
        "\nthe other candidates, decoded (offsets of the vertex layout; +0x54 in the primitive one):"
    );
    for ((layout, reg), values) in &shapes {
        let mut v: Vec<_> = values.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        println!(
            "  {layout} {reg}: {}",
            v.iter()
                .take(8)
                .map(|(x, n)| format!("{x:#x} x{n}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
}

/// DXGI formats by class, for the probe: `Some(true)` an unsigned integer format, `Some(false)` a
/// signed one, `None` any other (float, unorm, snorm, typeless or unknown).
fn dxgi_integer(f: i32) -> Option<bool> {
    // R32G32B32A32 3/4, R32G32B32 7/8, R16G16B16A16 12/14, R32G32 17/18, R10G10B10A2 25,
    // R8G8B8A8 30/32, R16G16 36/38, R32 42/43, R8G8 50/52, R16 57/59, R8 62/64.
    match f {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => Some(true),
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => Some(false),
        _ => None,
    }
}

/// One logged state of a placeholder pipeline (`VICTORY_NATIVE_GRAPHICS=probe`).
#[derive(Debug, Clone, PartialEq)]
struct Probed {
    how: String,
    targets: Vec<i32>,
    depth: i32,
    samples: u32,
    topology: u32,
    vertex: Vec<(u32, u32, u32)>,
}

/// The run's log lines "P.4 probe 1c8_<key>: <how> targets [..] depth D samples S topology T
/// vertex [(slot, stride, size), ..]", by directory name.
fn probed(log: &Path) -> BTreeMap<String, Vec<Probed>> {
    let text = String::from_utf8_lossy(&std::fs::read(log).expect("the run's log")).into_owned();
    let nums = |s: &str| -> Vec<i64> {
        s.split(|c: char| !(c.is_ascii_digit() || c == '-'))
            .filter_map(|n| n.parse().ok())
            .collect()
    };
    let mut out: BTreeMap<String, Vec<Probed>> = BTreeMap::new();
    for line in text.lines() {
        let Some(at) = line.find("P.4 probe 1c8_") else {
            continue;
        };
        let rest = &line[at + "P.4 probe ".len()..];
        let Some((name, rest)) = rest.split_once(": ") else {
            continue;
        };
        let field = |a: &str, b: &str| {
            rest.split(a)
                .nth(1)
                .and_then(|r| r.split(b).next())
                .unwrap_or("")
        };
        let Some(how) = rest.split(" targets ").next() else {
            continue;
        };
        let v = nums(field(" vertex ", "\u{0}"));
        out.entry(name.to_string()).or_default().push(Probed {
            how: how.to_string(),
            targets: nums(field(" targets ", "]"))
                .into_iter()
                .map(|n| n as i32)
                .collect(),
            depth: nums(field(" depth ", " ")).first().copied().unwrap_or(-1) as i32,
            samples: nums(field(" samples ", " ")).first().copied().unwrap_or(0) as u32,
            topology: nums(field(" topology ", " ")).first().copied().unwrap_or(0) as u32,
            vertex: v
                .chunks_exact(3)
                .map(|c| (c[0] as u32, c[1] as u32, c[2] as u32))
                .collect(),
        });
    }
    out
}

/// Phase B (`--probe LOG`): what the title drew each placeholder pipeline into, against its
/// header: the target slots `CB_SHADER_MASK` sets bound, an integer 16-bit export into an integer
/// target, depth tested or written only with a depth view, the formats and topology the same at
/// every draw, and the vertex buffer table's entries a VS loads bound.
fn probe(dump: &Path, log: &Path) {
    let runs = probed(log);
    let mut checks: BTreeMap<String, (usize, usize, String)> = BTreeMap::new();
    let mut note = |what: &str, ok: bool, name: &str| {
        let e = checks
            .entry(what.to_string())
            .or_insert((0, 0, String::new()));
        if ok {
            e.0 += 1;
        } else {
            e.1 += 1;
            if e.2.is_empty() {
                e.2 = name.to_string();
            }
        }
    };
    let (mut topologies, mut formats, mut samples) = (
        BTreeMap::<u32, usize>::new(),
        BTreeMap::<i32, usize>::new(),
        BTreeMap::<u32, usize>::new(),
    );
    for (name, states) in &runs {
        let dir = dump.join(name);
        let Some(header) = piece(&dir, 1) else {
            note("the logged pipeline is in the dump", false, name);
            continue;
        };
        note("the logged pipeline is in the dump", true, name);
        let at = if piece(&dir, 13).is_some() { 0x54 } else { 0 };
        let w = |o: usize| u32_at(&header, o + at).unwrap_or(0);
        let (col, mask, dc) = (w(0x070), w(0x078), w(0x0b8));
        let first = &states[0];
        note(
            "the same targets, depth and samples at every draw",
            states.iter().all(|s| {
                (&s.targets, s.depth, s.samples) == (&first.targets, first.depth, first.samples)
            }),
            name,
        );
        note(
            "the same topology at every draw",
            states.iter().all(|s| s.topology == first.topology),
            name,
        );
        for s in states {
            *topologies.entry(s.topology).or_default() += 1;
            *samples.entry(s.samples).or_default() += 1;
            for &t in &s.targets {
                *formats.entry(t).or_default() += 1;
            }
            let colour = !(col == 0 || (col == 1 && mask == 0xf));
            // Each slot the mask sets has a view with a format.
            if colour {
                let ok = (0..8)
                    .filter(|k| mask >> (4 * k) & 0xf != 0)
                    .all(|k| s.targets.get(k).is_some_and(|&f| f > 0));
                note(
                    "a view with a format at every slot CB_SHADER_MASK sets",
                    ok,
                    name,
                );
                // Export k (the k-th set nibble of COL_FORMAT) into the k-th set slot of the mask.
                let slots: Vec<usize> = (0..8).filter(|k| mask >> (4 * k) & 0xf != 0).collect();
                for (j, f) in (0..8)
                    .map(|k| col >> (4 * k) & 0xf)
                    .filter(|&f| f != 0)
                    .enumerate()
                {
                    let Some(&target) = slots.get(j).and_then(|&k| s.targets.get(k)) else {
                        continue;
                    };
                    match f {
                        7 => note(
                            "UINT16 exports into unsigned integer targets",
                            dxgi_integer(target) == Some(true),
                            name,
                        ),
                        8 => note(
                            "SINT16 exports into signed integer targets",
                            dxgi_integer(target) == Some(false),
                            name,
                        ),
                        4..=6 => note(
                            "FP16 / UNORM16 / SNORM16 exports into non-integer targets",
                            dxgi_integer(target).is_none(),
                            name,
                        ),
                        _ => {}
                    }
                }
            }
            // DB_DEPTH_CONTROL: Z_ENABLE (bit 1) or STENCIL_ENABLE (bit 0) only with a depth view.
            if dc & 3 != 0 {
                note(
                    "depth or stencil on only with a depth view bound",
                    s.depth > 0,
                    name,
                );
            } else {
                note(
                    "a depth view bound where depth and stencil are off (allowed)",
                    s.depth > 0,
                    name,
                );
            }
            // The vertex buffer table: each entry the VS loads (offset / 16) bound.
            if let Some(code) = stage_code(&dir, 9)
                && let Some(h) = heap_use(&code)
                && !h.table.is_empty()
            {
                let entries: BTreeSet<u32> = h
                    .table
                    .iter()
                    .flat_map(|&(n, off, _, _)| {
                        (0..(n as u32).div_ceil(4)).map(move |e| off / 16 + e)
                    })
                    .collect();
                let bound: BTreeSet<u32> = s.vertex.iter().map(|v| v.0).collect();
                note(
                    "every vertex buffer table entry the VS loads bound",
                    entries.is_subset(&bound),
                    name,
                );
                note(
                    "those vertex buffers with a stride",
                    s.vertex
                        .iter()
                        .filter(|v| entries.contains(&v.0))
                        .all(|v| v.1 > 0),
                    name,
                );
            }
        }
    }
    println!(
        "{} placeholder pipelines logged, {} states",
        runs.len(),
        runs.values().map(Vec::len).sum::<usize>()
    );
    for (what, (ok, bad, ex)) in &checks {
        println!(
            "  {what}: {ok} hold, {bad} do not{}",
            if *bad > 0 {
                format!(" (e.g. {ex})")
            } else {
                String::new()
            }
        );
    }
    println!("topologies (the title's numbers): {topologies:?}");
    println!("samples: {samples:?}");
    let mut f: Vec<_> = formats.into_iter().collect();
    f.sort_by(|a, b| b.1.cmp(&a.1));
    println!("target formats (DXGI; -1 none): {f:?}");
}

/// Every 0x1c8 description rebuilt and translated, stage by stage; the reasons of those that are not.
fn translate_all(dump: &Path, ok_file: Option<&String>, verbose: bool) {
    use victory_shader::native::{GraphicsPieces, graphics_stages};
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(dump)
        .expect("the dump folder")
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("1c8_"))
        })
        .collect();
    dirs.sort();
    let mut reasons: BTreeMap<String, Vec<String>> = BTreeMap::new();
    // `K_REFUSED=<file>`: every refusal, "name stage reason" a line (for `--heaps`).
    let mut refused: Vec<String> = Vec::new();
    let (mut rebuilt, mut vs_ok, mut ps_ok, mut whole) = (0, 0, 0, 0);
    let mut ok_list = Vec::new();
    for dir in &dirs {
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let pieces = |code: usize| -> Option<(Vec<u8>, Vec<u8>)> {
            Some((piece(dir, code)?, piece(dir, code + 2)?))
        };
        let (ps, vs, prim) = (pieces(5), pieces(9), pieces(13));
        fn view(p: &Option<(Vec<u8>, Vec<u8>)>) -> Option<GraphicsPieces<'_>> {
            p.as_ref().map(|(c, m)| GraphicsPieces { code: c, meta: m })
        }
        let Some(header) = piece(dir, 1) else {
            reasons
                .entry("no pipeline header in the dump".into())
                .or_default()
                .push(name);
            continue;
        };
        let (vertex, pixel) =
            match graphics_stages(&header, root_flags(dir), view(&ps), view(&vs), view(&prim)) {
                Ok(stages) => stages,
                Err(e) => {
                    reasons
                        .entry(format!("rebuild: {e}"))
                        .or_default()
                        .push(name);
                    continue;
                }
            };
        rebuilt += 1;
        let mut all = true;
        for (label, stage) in
            std::iter::once(("VS", Some(vertex))).chain(std::iter::once(("PS", pixel)))
        {
            let Some(stage) = stage else { continue };
            let result = victory_shader::emit::graphics_container(&stage).and_then(|c| {
                // (A translator panic, a bug of ours, counts as a program that does not translate.)
                std::panic::catch_unwind(|| victory_shader::emit::translate(&c).map(|_| ()))
                    .unwrap_or(Err(victory_shader::ShaderError::Malformed(
                        "the translator panicked",
                    )))
            });
            match result {
                Ok(()) => {
                    if label == "VS" {
                        vs_ok += 1
                    } else {
                        ps_ok += 1
                    }
                }
                Err(e) => {
                    all = false;
                    refused.push(format!("{name} {label} {e}"));
                    reasons
                        .entry(format!("{label}: {e}"))
                        .or_default()
                        .push(name.clone());
                }
            }
        }
        if all {
            whole += 1;
            ok_list.push(name);
        }
    }
    if let Ok(f) = std::env::var("K_REFUSED") {
        std::fs::write(f, refused.join("\n")).expect("the refusals file");
    }
    println!(
        "{} 0x1c8 descriptions: {rebuilt} rebuild; their VS translate {vs_ok}, PS {ps_ok}; {whole} translate whole",
        dirs.len()
    );
    let mut by_size: Vec<_> = reasons.into_iter().collect();
    by_size.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
    for (why, names) in &by_size {
        println!("{:6}  {why}  (e.g. {})", names.len(), names[0]);
        if verbose {
            for n in names.iter().take(5) {
                println!("          {n}");
            }
        }
    }
    if let Some(f) = ok_file {
        std::fs::write(f, ok_list.join("\n") + "\n").expect("the --ok file");
    }
}

fn main() {
    if std::env::var("K_HOST").map_or(true, |v| v != "generic") {
        victory_shader::emit::set_host_max_wave(64);
        victory_shader::emit::set_host_rdna(true);
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ok_file = args
        .iter()
        .position(|a| a == "--ok")
        .and_then(|i| args.get(i + 1));
    // The dump: the first argument that is neither a switch nor the value of `--ok`.
    let dump = args
        .iter()
        .enumerate()
        .find(|&(i, a)| {
            !a.starts_with('-')
                && (i == 0 || !["--ok", "--at", "--probe"].contains(&args[i - 1].as_str()))
        })
        .map(|(_, a)| a);
    let Some(dump) = dump else {
        eprintln!(
            "usage: p4_gfx DUMP_DIR [--ok FILE] [-v] | DUMP_DIR --fields [--primitive] [--at OFFSET]"
        );
        std::process::exit(2);
    };
    if let Some(log) = args
        .iter()
        .position(|a| a == "--probe")
        .and_then(|i| args.get(i + 1))
    {
        probe(Path::new(dump), Path::new(log));
        return;
    }
    if args.iter().any(|a| a == "--state") {
        state(Path::new(dump));
        return;
    }
    if args.iter().any(|a| a == "--heaps") {
        heaps(Path::new(dump));
        return;
    }
    if args.iter().any(|a| a == "--fields") {
        // `--primitive`: the primitive + pixel shader pipelines (the primitive shader's facts where
        // the vertex shader's are read).
        let (pipes, skipped) = pipelines(Path::new(dump), args.iter().any(|a| a == "--primitive"));
        for (why, n) in &skipped {
            println!("left out: {n} {why}");
        }
        let at = args
            .iter()
            .position(|a| a == "--at")
            .and_then(|i| args.get(i + 1))
            .map(|v| {
                usize::from_str_radix(v.trim_start_matches("0x"), 16)
                    .expect("--at takes a hexadecimal offset")
            });
        fields(&pipes, at);
        input_table(&pipes);
        waves(&pipes);
        rsrc1(&pipes);
        return;
    }
    translate_all(Path::new(dump), ok_file, args.iter().any(|a| a == "-v"));
}
