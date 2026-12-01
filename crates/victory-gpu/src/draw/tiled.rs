use super::*;
use crate::host::tiles;

const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
const RECORDS_READ: u32 = 1024;

fn span(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, None) | View::Unordered(r, _, None) => {
            let (data, len) = crate::resource::buffer_bytes(*r as This)?;
            Some((data as u64, len))
        }
        _ => crate::descriptor::host::buffer_range(view),
    }
}

fn texture(r: usize, writes: bool) -> Option<(u8, u64, u64, u32)> {
    let (_, desc) = crate::resource::texture_memory(r as This)?;
    let [width, height, format, mips] = desc.shape();
    Some((
        if writes {
            tiles::TEXTURE_WRITE
        } else {
            tiles::TEXTURE
        },
        r as u64,
        u64::from(width) << 32 | u64::from(height),
        format | mips << 16,
    ))
}

fn viewed(view: &View, stride: u32) -> Option<(u8, u64, u64, u32)> {
    let writes = view_kind(view) == Some(ResourceType::Uav);
    match view {
        View::Constant(address, size) => {
            Some((tiles::CONSTANT, *address, u64::from(*size), 0))
        }
        View::Sampler(_) | View::ConsoleSampler(_) => None,
        View::Shader(_, Some(desc)) if desc[1] == STRUCTURE => Some((
            tiles::STRUCTURE,
            crate::descriptor::host::view_address(view)?,
            0,
            0,
        )),
        _ => {
            if let Some((start, len)) = span(view) {
                let kind = if writes { tiles::WRITE } else { tiles::READ };
                return Some((kind, start, len, stride));
            }
            match view {
                View::Shader(r, _) | View::Unordered(r, _, _) => texture(*r, writes),
                View::Placed(_, _, desc) => Some((
                    tiles::PLACED_TEXTURE,
                    u64::from(desc[10]) | u64::from(desc[11]) << 32,
                    0,
                    u32::from(writes),
                )),
                _ => None,
            }
        }
    }
}

impl State {
    pub(super) fn tiled(
        &self,
        list: &HostList,
        p: &HostPipeline,
        compute: bool,
        indexed: bool,
        indirect: Option<(u32, u32, u32, u64, Option<u64>)>,
    ) {
        let raw = list.list.as_raw();
        if !tiles::wanted(raw) {
            return;
        }
        let mut items: Vec<(u8, u64, u64, u32)> = Vec::with_capacity(48);
        if !p.compute && !p.mesh {
            for (slot, v) in self.vertex.iter().enumerate() {
                if p.slots & 1 << slot != 0 && v.address != 0 && v.size != 0 {
                    items.push((tiles::VERTEX, v.address, u64::from(v.size), v.stride));
                }
            }
            if indexed {
                let v = self.index;
                items.push((tiles::INDEX, v.address, u64::from(v.size), v.format));
            }
        }
        let roots = self.roots_ref(compute);
        let rooted = |slot: u8| match roots.get(usize::from(slot)) {
            Some(&Root::View(address)) => Some(address),
            _ => None,
        };
        for stage in &p.stages {
            let t = stage.translated();
            for (views, kind) in [
                (&stage.root_cbvs, tiles::ROOT_CONSTANT),
                (&stage.root_srvs, tiles::ROOT_READ),
                (&stage.root_uavs, tiles::ROOT_WRITE),
            ] {
                for &(slot, param) in views {
                    if Some(param) == stage.page_param
                        || slot == victory_shader::emit::SLOT_FAULTS
                    {
                        continue;
                    }
                    if slot == victory_shader::emit::SLOT_MEMORY {
                        items.push((tiles::BY_ADDRESS, 0, 0, 0));
                    } else if slot == victory_shader::emit::SLOT_STRIDES {
                        items.push((tiles::BY_INDEX, 0, 0, 0));
                    } else if let Some(address) = rooted(slot) {
                        items.push((kind, address, 0, u32::from(slot)));
                    }
                }
            }
            for u in &t.host.user_data {
                if u.root == RootType::Other(victory_shader::emit::USER_ROOT_ADDRESS)
                    && let Some(address) = rooted(u.slot)
                {
                    items.push((tiles::ROOT_ADDRESS, address, 0, u32::from(u.slot)));
                }
            }
            for group in &t.tables.groups {
                let Some(&Root::Table(table)) = roots.get(usize::from(group.slot)) else {
                    continue;
                };
                let Some(heap) = self.heap_of(table).filter(|heap| !heap.samplers()) else {
                    continue;
                };
                let held = |at: u64| heap.index(at).is_some() && heap.index(at + 31).is_some();
                for u in &group.entries {
                    let at = table + u64::from(u.table_offset_dwords) * 4;
                    if held(at)
                        && let Some(found) =
                            crate::descriptor::view(at).and_then(|view| viewed(&view, u.stride))
                    {
                        items.push(found);
                    }
                }
                for index in &group.indexed {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    let k = index.byte_offset.wrapping_add(constant << index.shift) / 32;
                    if group.entry(k).is_some() {
                        continue;
                    }
                    let at = table + u64::from(k) * 32;
                    if held(at)
                        && let Some(found) =
                            crate::descriptor::view(at).and_then(|view| viewed(&view, 0))
                    {
                        items.push(found);
                    }
                }
            }
        }
        let mut work = 0u64;
        if let Some((kind, stride, max, arguments, count)) = indirect {
            let stride = stride.clamp(4, 256);
            items.push((
                tiles::ARGUMENTS,
                arguments,
                u64::from(stride) * u64::from(max.max(1)),
                stride,
            ));
            let mut records = max;
            if let Some(at) = count {
                items.push((tiles::COUNT, at, 4, 0));
                let mut word = [0; 4];
                crate::host::read_there(at as *const u8, &mut word);
                records = records.min(u32::from_le_bytes(word));
            }
            let mut bytes = vec![0; (records.min(RECORDS_READ) * stride) as usize];
            crate::host::read_there(arguments as *const u8, &mut bytes);
            for record in bytes.chunks_exact(stride as usize) {
                let word = |n: usize| {
                    record
                        .get(n * 4..n * 4 + 4)
                        .map_or(0, |w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                };
                work += match kind {
                    0 | 1 => u64::from(word(0).min(1 << 24)) * u64::from(word(1).min(1 << 16)),
                    _ => {
                        u64::from(word(0).min(1 << 16))
                            * u64::from(word(1).clamp(1, 1 << 16))
                            * u64::from(word(2).clamp(1, 1 << 16))
                    }
                };
            }
        }
        tiles::reads(raw, &items, work);
    }
}
