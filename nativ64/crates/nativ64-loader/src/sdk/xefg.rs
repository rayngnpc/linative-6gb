//! Intel XeFG model and tensor descriptions for vkx's Vulkan compute passes.
//! The shader archive and model are independently pinned. The model uses a
//! private recording device, never the application's D3D12 or presentation queue.
mod bridge;
pub mod worker;
use super::{intel, Provider};
use nativ64_vkx::xefg::{Program, Programs};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::OnceLock;

struct Library {
    base: usize,
    programs: Programs,
}
static LIB: OnceLock<Library> = OnceLock::new();
fn library() -> Option<&'static Library> {
    LIB.get()
}

const FFX_DEPTH_INVERTED: u32 = 8;
const FFX_DEPTH_INFINITE: u32 = 16;
type M4 = [[f32; 4]; 4];
const IDENTITY: M4 = [
    [1., 0., 0., 0.],
    [0., 1., 0., 0.],
    [0., 0., 1., 0.],
    [0., 0., 0., 1.],
];
#[derive(Clone, Copy)]
#[repr(C)]
struct Prepare {
    upscaler_flags: u32,
    fov: f32,
    near: f32,
    far: f32,
    jitter: [f32; 2],
    motion_scale: [f32; 2],
}
fn view_to_clip(fov: f32, aspect: f32, near: f32, far: f32, inverted: bool, infinite: bool) -> M4 {
    let y = 1. / (0.5 * fov).tan();
    let (a, b) = match (inverted, infinite || !far.is_finite() || far <= near) {
        (true, true) => (0., near),
        (false, true) => (1., -near),
        (true, false) => (near / (near - far), far * near / (far - near)),
        (false, false) => (far / (far - near), -far * near / (far - near)),
    };
    [
        [y / aspect, 0., 0., 0.],
        [0., y, 0., 0.],
        [0., 0., a, 1.],
        [0., 0., b, 0.],
    ]
}

struct Kernel {
    program: &'static Program,
    slots: Vec<(usize, usize, bool)>,
    sampler: [u32; 13],
}
unsafe extern "C" {
    fn vkx_xefg_root(
        data: *const u8,
        len: usize,
        bindings: *const u32,
        count: usize,
        slots: *mut u32,
        sampler: *mut u32,
    ) -> i32;
}
impl Kernel {
    fn new(dxbc: &[u8]) -> Option<Self> {
        let digest = nativ64_vkx::trust::hex(&nativ64_vkx::trust::sha256(dxbc));
        let program = library()?.programs.get(&digest)?;
        let mut arrays = BTreeSet::new();
        let mut decorations = BTreeMap::new();
        let mut array_bindings = BTreeSet::new();
        let mut code = program.words.get(5..)?;
        while !code.is_empty() {
            let len = (code[0] >> 16) as usize;
            if len == 0 {
                return None;
            }
            let op = code.get(..len)?;
            match op[0] & 65535 {
                71 if op.get(2) == Some(&33) => {
                    decorations.insert(*op.get(1)?, *op.get(3)?);
                }
                25 if op.get(5) == Some(&1) => {
                    arrays.insert(*op.get(1)?);
                }
                32 if arrays.contains(op.get(3)?) => {
                    arrays.insert(*op.get(1)?);
                }
                59 if arrays.contains(op.get(1)?) => {
                    array_bindings.insert(*decorations.get(op.get(2)?)?);
                }
                _ => (),
            }
            code = &code[len..];
        }
        let bindings: Vec<u32> = program
            .bindings
            .iter()
            .map(|&(slot, ty)| if ty == 0 { u32::MAX } else { slot })
            .collect();
        let mut decoded = vec![0u32; bindings.len() * 2];
        let mut sampler = [0; 13];
        // The native renderer already decodes RTS0 version 1.0 and 1.1.
        if unsafe {
            vkx_xefg_root(
                dxbc.as_ptr(),
                dxbc.len(),
                bindings.as_ptr(),
                bindings.len(),
                decoded.as_mut_ptr(),
                sampler.as_mut_ptr(),
            )
        } != 1
        {
            return None;
        }
        let slots = bindings
            .iter()
            .zip(decoded.chunks_exact(2))
            .map(|(slot, pair)| {
                (
                    pair[0] as usize,
                    pair[1] as usize,
                    array_bindings.contains(slot),
                )
            })
            .collect();
        Some(Self {
            program,
            slots,
            sampler,
        })
    }
}

pub(super) fn resolve(dll: &str, name: &str) -> Option<u64> {
    if dll.eq_ignore_ascii_case("dxgi.dll") && name == "CreateDXGIFactory1" {
        return Some(bridge::factory_address() as u64);
    }
    intel::resolve(dll, name)
}

fn install(path: &Path, archive: &Path, hdr: bool) -> Result<(), String> {
    if !path.is_absolute()
        || !archive.is_absolute()
        || path.file_name().and_then(|x| x.to_str()) != Some("libxess_fg.dll")
        || path.canonicalize().as_deref().ok() != Some(path)
    {
        return Err("expected absolute XeFG runtime paths".into());
    }
    let dll = std::fs::read(path).map_err(|e| e.to_string())?;
    let data = std::fs::read(archive).map_err(|e| e.to_string())?;
    let programs = nativ64_vkx::xefg::load(&dll, &data, hdr)?;
    let loaded = crate::module::load_sdk(path, &|b| Provider::XeFg.verify(b), resolve)
        .map_err(|e| e.to_string())?;
    if loaded.size <= 0x1874c0 {
        return Err("XeFG model image is incomplete".into());
    }
    crate::module::init(loaded.base)?;
    LIB.set(Library {
        base: loaded.base as usize,
        programs,
    })
    .map_err(|_| "duplicate XeFG installation".into())
}

#[cfg(test)]
pub(super) fn exercise(dir: &Path) {
    install(
        &dir.join("libxess_fg.dll"),
        &dir.join("xefg-vulkan.bin"),
        false,
    )
    .unwrap();
    assert!(crate::threads::adopt(&mut || {
        let frame = Prepare {
            upscaler_flags: 8,
            near: 0.1,
            far: 1000.,
            fov: 1.1,
            jitter: [0.; 2],
            motion_scale: [640., 384.],
        };
        let mut m = bridge::Model::new([0x1002, 0x7550], [960, 576], [640, 384], 28, 1).unwrap();
        for i in 0..3 {
            let (ops, tensors) = m.run(&frame, &frame).unwrap();
            let kernels: BTreeSet<_> = ops
                .iter()
                .filter_map(|op| match op {
                    bridge::Op::Run(d) => Some(d.kernel.program.id),
                    _ => None,
                })
                .collect();
            eprintln!(
                "XeFG model frame {i} ops={} kernels={} tensors={}",
                ops.len(),
                kernels.len(),
                tensors.len()
            );
            assert!(!kernels.is_empty());
            assert_eq!(tensors.is_empty(), i > 0);
            m.recycle(ops);
        }
    }));
}
