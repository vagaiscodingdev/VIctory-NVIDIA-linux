use std::sync::OnceLock;

pub const LOOPS: u32 = 56;
pub const MISSING: u32 = 0;
pub const FIRST: u32 = 1;
pub const LAST: u32 = 3;
pub const STARTED: u32 = 5;
pub const CAPPED: u32 = 8;
pub const VISITS: u32 = CAPPED + LOOPS;
pub const NODE: u32 = VISITS + 1;
pub const NODE_WORDS: u32 = 19;
pub const RING: u32 = NODE + NODE_WORDS;
pub const RING_SLOTS: u32 = 64;
pub const RING_WORDS: u32 = 12;
pub const WORDS: u32 = RING + RING_SLOTS * RING_WORDS;
pub const BASE: u32 = super::shader::MEMORY_FAULTS + super::ray_probe::WORDS;

pub fn named() -> &'static str {
    static NAMED: OnceLock<String> = OnceLock::new();
    NAMED.get_or_init(|| {
        if cfg!(feature = "diagnostics") {
            crate::envs::var("VICTORY_LOOP_PROBE").unwrap_or_default()
        } else {
            String::new()
        }
    })
}

pub const TAGS: u32 = WORDS;
pub const CAPS: u32 = TAGS + super::shader::MEMORY_FAULTS;
pub const CAP_SLOTS: u32 = 64;
pub const TAG_WORDS: u32 = super::shader::MEMORY_FAULTS + 2 * CAP_SLOTS;

pub fn tags() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    cfg!(feature = "diagnostics")
        && *ON.get_or_init(|| crate::envs::var_os("VICTORY_FAULT_TAGS").is_some_and(|v| v == "1"))
}

pub fn tag_of(container: &[u8]) -> Option<u32> {
    tags().then(|| {
        let hash = blake3::hash(container);
        u32::from_be_bytes(hash.as_bytes()[..4].try_into().unwrap())
    })
}

pub fn enabled() -> bool {
    !named().is_empty()
}

pub fn applies_to(container: &[u8]) -> bool {
    enabled() && blake3::hash(container).to_hex().starts_with(named())
}

pub fn revision() -> String {
    format!("victory loop probe 3 {}", named())
}
