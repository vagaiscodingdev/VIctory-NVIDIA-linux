pub const MADE: u32 = 1 << 13;
pub const ENTERED: u32 = 2 << 13;
pub const TEXTURE: u32 = 3 << 13;

pub fn named() -> &'static str {
    static NAMED: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    NAMED.get_or_init(|| crate::envs::var("VICTORY_SHADER_SICK").unwrap_or_default())
}

pub fn applies_to(container: &[u8]) -> bool {
    let named = named();
    if named.is_empty() {
        return false;
    }
    let hash = blake3::hash(container).to_hex();
    named
        .split(',')
        .any(|n| !n.is_empty() && hash.starts_with(n))
}

pub fn over() -> f32 {
    static OVER: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *OVER.get_or_init(|| {
        crate::envs::var("VICTORY_SHADER_SICK_OVER")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|v: &f32| *v > 0.0)
            .unwrap_or(65504.0)
    })
}

pub fn revision() -> String {
    format!("victory shader sick 1 {} over {}", named(), over())
}
