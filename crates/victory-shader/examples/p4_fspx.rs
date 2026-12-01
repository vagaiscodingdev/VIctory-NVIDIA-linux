//! P.4 harness: device method 0x218's pieces, as dumped by
//! `VICTORY_NATIVE_PSO_DUMP`, put back together as an `FSPX` program (as
//! `victory_gpu::device::native_compute` does) and translated. Prints the
//! errors grouped, most first.
//!
//! cargo run --release -p victory-shader --example p4_fspx -- DUMP_DIR [-v]

use std::collections::BTreeMap;

fn piece(dir: &std::path::Path, word: usize) -> Option<Vec<u8>> {
    let prefix = format!("w{word}_");
    std::fs::read_dir(dir).ok()?.flatten().find_map(|e| {
        let name = e.file_name().into_string().ok()?;
        name.starts_with(&prefix).then(|| std::fs::read(e.path()).ok()).flatten()
    })
}

pub fn assemble(packet: &[u8], hash: &[u8], code: &[u8], meta: &[u8], root_flags: Option<u32>) -> Vec<u8> {
    let flags = root_flags.map(u32::to_le_bytes);
    let mut pieces: Vec<(u32, &[u8])> = vec![(0, packet), (1, hash), (6, code), (7, meta)];
    if let Some(f) = &flags {
        pieces.push((victory_shader::native::FSPX_ROOT_FLAGS, f));
    }
    let mut fspx = vec![0u8; 0x10 + 16 * pieces.len()];
    let mut table = Vec::new();
    for &(kind, bytes) in &pieces {
        while fspx.len() % 16 != 0 {
            fspx.push(0);
        }
        table.push((kind, fspx.len() as u32, bytes.len() as u32));
        fspx.extend_from_slice(bytes);
    }
    let size = fspx.len() as u32;
    fspx[0..4].copy_from_slice(b"FSPX");
    fspx[4..8].copy_from_slice(&1u32.to_le_bytes());
    fspx[8..12].copy_from_slice(&(pieces.len() as u32).to_le_bytes());
    fspx[12..16].copy_from_slice(&size.to_le_bytes());
    for (i, (kind, offset, len)) in table.into_iter().enumerate() {
        let at = 0x10 + 16 * i;
        fspx[at..at + 4].copy_from_slice(&kind.to_le_bytes());
        fspx[at + 4..at + 8].copy_from_slice(&offset.to_le_bytes());
        fspx[at + 8..at + 12].copy_from_slice(&len.to_le_bytes());
    }
    let total = 0x24 + 8 + fspx.len();
    let mut c = Vec::with_capacity(total);
    c.extend_from_slice(b"DXBC");
    c.extend_from_slice(&[0x11; 16]);
    c.extend_from_slice(&1u16.to_le_bytes());
    c.extend_from_slice(&0u16.to_le_bytes());
    c.extend_from_slice(&(total as u32).to_le_bytes());
    c.extend_from_slice(&1u32.to_le_bytes());
    c.extend_from_slice(&0x24u32.to_le_bytes());
    c.extend_from_slice(b"ACCC");
    c.extend_from_slice(&(fspx.len() as u32).to_le_bytes());
    c.extend_from_slice(&fspx);
    c
}

/// One program of the dump: rebuilt and translated; `Err` says why not.
fn one(d: &std::path::Path, root_flags: &std::collections::HashMap<String, u32>) -> Result<u64, String> {
    let name = d.file_name().unwrap().to_string_lossy().into_owned();
    let (Some(packet), Some(hash), Some(code), Some(meta)) = (piece(d, 1), piece(d, 3), piece(d, 5), piece(d, 7)) else {
        return Err("a piece missing from the dump".into());
    };
    // The title's root signature flags of this program, collected in game
    // (`VICTORY_NATIVE_ROOT_LOG`; `K_ROOT_FLAGS=0`: without them).
    let flags = root_flags.get(name.trim_start_matches("218_")).copied();
    let c = assemble(&packet, &hash, &code, &meta, flags);
    if std::env::var_os("VICTORY_WHY_D1").is_some() || std::env::var_os("VICTORY_WHY_ADDRESS").is_some() || std::env::var_os("VICTORY_WHY_DESCRIPTOR").is_some() || std::env::var_os("VICTORY_WHY_DEAD").is_some() {
        eprintln!("PROGRAM {name}");
    }
    // `K_DIS=<program>` (a code address): that program's native code, one instruction a
    // line (offset, name, operands), on stderr.
    if std::env::var("K_DIS").is_ok_and(|p| name.ends_with(&p))
        && let Ok(ct) = victory_shader::Container::parse(&c)
        && let Ok(ps) = victory_shader::native_programs(ct.part(victory_shader::FourCC::ACCC).unwrap().data)
    {
        for p in &ps {
            for i in victory_shader::gfx10::decode(&p.code).unwrap_or_default() {
                eprintln!("{:#07x} {:<24} {:?}", i.offset, i.name().unwrap_or("?"), i.fields(true));
            }
        }
    }
    let parsed = victory_shader::Container::parse(&c)
        .map_err(|e| e.to_string())
        .and_then(|c| victory_shader::native_programs(c.part(victory_shader::FourCC::ACCC).unwrap().data).map_err(|e| format!("fspx: {e}")));
    parsed.and_then(|_| match std::panic::catch_unwind(|| victory_shader::emit::translate(&c).map(|s| {
        // The whole result's fingerprint (`K_DXIL_HASHES`): the DXIL and everything the host binds.
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        format!("{s:?}").hash(&mut h);
        h.finish()
    })) {
        Ok(r) => r.map_err(|e| format!("translate: {e}")),
        Err(p) => Err(format!(
            "PANIC: {}",
            p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_default()
        )),
    })
}

fn main() {
    // The host the game runs on, as the layer tells the translator from the
    // device's caps (victory-gpu host.rs): an AMD RDNA card, waves of 32 and
    // 64 (the RX 7900 XT). `K_HOST=generic`: no host-specific forms.
    if std::env::var("K_HOST").map_or(true, |v| v != "generic") {
        victory_shader::emit::set_host_max_wave(64);
        victory_shader::emit::set_host_rdna(true);
    }
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).expect("DUMP_DIR"));
    let verbose = args.iter().any(|a| a == "-v");
    // `--ok FILE`: the code addresses (directory names after `218_`) of the
    // programs that translate, one a line.
    let ok_file = args.iter().position(|a| a == "--ok").and_then(|i| args.get(i + 1)).cloned();
    let mut ok_list = Vec::new();
    let root_flags: std::collections::HashMap<String, u32> = if std::env::var_os("K_ROOT_FLAGS").is_some_and(|v| v == "0") {
        Default::default()
    } else {
        std::fs::read_to_string(std::env::var("K_ROOT_FLAGS").unwrap_or_else(|_| "bench/p4-root-flags.txt".into()))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| {
                let mut w = l.split_whitespace();
                Some((w.next()?.to_owned(), u32::from_str_radix(w.next()?.trim_start_matches("0x"), 16).ok()?))
            })
            .collect()
    };
    let mut dirs: Vec<_> = std::fs::read_dir(&dir).expect("dump dir").flatten().map(|e| e.path()).collect();
    dirs.sort();
    dirs.retain(|d| d.file_name().is_some_and(|n| n.to_string_lossy().starts_with("218_")));
    // One program at a time per thread, on every core (`K_JOBS=N` to limit;
    // 1: as before). The translator's host settings are global, its scratch
    // per thread (the layer translates on several threads too). Results are
    // put back in the dump's order, so the output is the same as one thread's.
    let jobs = std::env::var("K_JOBS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
        .clamp(1, 64);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<std::sync::Mutex<Option<Result<u64, String>>>> = dirs.iter().map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..jobs {
            std::thread::Builder::new()
                // The analyses recurse deeply: the main thread's 8 MiB, not a spawned thread's 2.
                .stack_size(64 << 20)
                .spawn_scoped(scope, || loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(d) = dirs.get(i) else { break };
                    *results[i].lock().unwrap() = Some(one(d, &root_flags));
                })
                .expect("spawn a harness thread");
        }
    });
    let mut errors: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let (mut ok, total) = (0, dirs.len());
    let mut hashes: Vec<String> = Vec::new();
    for (d, r) in dirs.iter().zip(results) {
        let name = d.file_name().unwrap().to_string_lossy().into_owned();
        match r.into_inner().unwrap().expect("every program run") {
            Ok(fingerprint) => {
                ok += 1;
                ok_list.push(name.trim_start_matches("218_").to_owned());
                hashes.push(format!("{} {fingerprint:016x}", name.trim_start_matches("218_")));
            }
            Err(e) if std::env::var_os("K_FULL_ERRORS").is_some() => errors.entry(e).or_default().push(name),
            Err(e) => {
                // One group per kind of error: without the code offset.
                let e = match (e.find(" code at "), e.rfind(": ")) {
                    (Some(_), Some(i)) => format!("translate: {}", &e[i + 2..]),
                    _ => e,
                };
                errors.entry(e).or_default().push(name)
            }
        }
    }
    println!("{ok} of {total} translate");
    if let Some(f) = ok_file {
        std::fs::write(f, ok_list.join("\n") + "\n").expect("write --ok file");
    }
    // `K_DXIL_HASHES=<file>`: each translating program with a fingerprint of its whole result
    // (the DXIL and all the host binds for it), to show that a change to the translator's
    // speed changes no output: compare the files of two builds.
    if let Some(f) = std::env::var_os("K_DXIL_HASHES") {
        std::fs::write(f, hashes.join("\n") + "\n").expect("write K_DXIL_HASHES file");
    }
    let mut by: Vec<_> = errors.into_iter().collect();
    by.sort_by_key(|(_, v)| std::cmp::Reverse(v.len()));
    for (e, v) in by {
        println!("{:5}  {e}   e.g. {}", v.len(), v[0]);
        if verbose {
            for n in v.iter().take(5) {
                println!("         {n}");
            }
        }
    }
}
