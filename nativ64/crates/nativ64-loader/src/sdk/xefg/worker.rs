//! Model calls run on a single host-adopted thread. The Vulkan producer
//! consumes a borrowed list of tensor descriptions and compute operations.
use super::{bridge, install, Prepare};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, OnceLock};

static DIRECTORY: OnceLock<PathBuf> = OnceLock::new();
static INITIALIZED: OnceLock<Result<bool, String>> = OnceLock::new();

#[repr(C)]
struct Tensor {
    size: [u32; 2],
    layers: u32,
    format: u32,
    data: *const u8,
    bytes: usize,
}
#[repr(C)]
#[derive(Default)]
struct Binding {
    slot: u32,
    kind: u32,
    index: u32,
    array: u32,
}
#[repr(C)]
struct Command {
    id: u32,
    groups: [u32; 3],
    count: u32,
    push_bytes: u32,
    words: *const u32,
    word_count: usize,
    push: *const u32,
    sampler: *const u32,
    bindings: [Binding; 17],
}
const _: () =
    assert!(size_of::<Tensor>() == 32 && size_of::<Command>() == 328 && size_of::<Prepare>() == 32);

type Batch = (Vec<bridge::Op>, Vec<bridge::Tensor>);
type Consume =
    unsafe extern "C" fn(*mut c_void, *const Tensor, usize, *const Command, usize) -> i32;
struct Request {
    frames: [Prepare; 2],
    previous: Vec<bridge::Op>,
}
struct Worker {
    sender: Option<mpsc::SyncSender<Request>>,
    receiver: mpsc::Receiver<Result<Batch, String>>,
    thread: Option<std::thread::JoinHandle<()>>,
    previous: Vec<bridge::Op>,
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

unsafe extern "C" fn create(
    vendor: u32,
    device: u32,
    w: u32,
    h: u32,
    rw: u32,
    rh: u32,
    hdr: u32,
    flags: u32,
) -> *mut c_void {
    let Some(dir) = DIRECTORY.get() else {
        return std::ptr::null_mut();
    };
    let hdr = hdr != 0;
    let status = INITIALIZED.get_or_init(|| {
        super::intel::ensure_root_signatures()?;
        install(
            &dir.join("libxess_fg.dll"),
            &dir.join("xefg-vulkan.bin"),
            hdr,
        )?;
        Ok(hdr)
    });
    if status.as_ref().ok() != Some(&hdr) {
        eprintln!("vkx: cannot use XeFG model for this display: {status:?}");
        return std::ptr::null_mut();
    }
    let (sender, jobs) = mpsc::sync_channel::<Request>(0);
    let (responses, receiver) = mpsc::sync_channel(0);
    let (started, ready) = mpsc::sync_channel(1);
    let thread = std::thread::Builder::new()
        .name("vkx-xefg".into())
        .stack_size(8 << 20)
        .spawn(move || {
            crate::threads::adopt(&mut || {
                let mut model = match bridge::Model::new(
                    [vendor, device],
                    [w, h],
                    [rw, rh],
                    if hdr { 24 } else { 28 },
                    flags,
                ) {
                    Ok(m) => m,
                    Err(e) => {
                        eprintln!("vkx: {e}");
                        return;
                    }
                };
                if started.send(()).is_err() {
                    return;
                }
                while let Ok(request) = jobs.recv() {
                    if !request.previous.is_empty() {
                        model.recycle(request.previous);
                    }
                    if responses
                        .send(model.run(&request.frames[0], &request.frames[1]))
                        .is_err()
                    {
                        break;
                    }
                }
            });
        });
    let Ok(thread) = thread else {
        return std::ptr::null_mut();
    };
    if ready.recv().is_err() {
        let _ = thread.join();
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(Worker {
        sender: Some(sender),
        receiver,
        thread: Some(thread),
        previous: Vec::new(),
    }))
    .cast()
}
unsafe extern "C" fn destroy(handle: *mut c_void) {
    if !handle.is_null() {
        drop(Box::from_raw(handle.cast::<Worker>()));
    }
}
unsafe extern "C" fn record(
    handle: *mut c_void,
    pair: *const [Prepare; 2],
    context: *mut c_void,
    consume: Consume,
) -> i32 {
    let Some(worker) = handle.cast::<Worker>().as_mut() else {
        return 0;
    };
    let Some(frames) = pair.as_ref() else {
        return 0;
    };
    let request = Request {
        frames: *frames,
        previous: std::mem::take(&mut worker.previous),
    };
    if !worker
        .sender
        .as_ref()
        .is_some_and(|s| s.send(request).is_ok())
    {
        return 0;
    }
    let (ops, tensors) = match worker.receiver.recv() {
        Ok(Ok(batch)) => batch,
        Ok(Err(e)) => {
            eprintln!("vkx: {e}");
            return 0;
        }
        Err(_) => return 0,
    };
    let descriptions: Vec<_> = tensors
        .iter()
        .map(|t| Tensor {
            size: t.size,
            layers: t.layers,
            format: t.format,
            data: t.data.as_ptr(),
            bytes: t.data.len(),
        })
        .collect();
    let mut commands = Vec::with_capacity(ops.len());
    for op in &ops {
        let mut cmd = Command {
            id: 0,
            groups: [0; 3],
            count: 0,
            push_bytes: 0,
            words: std::ptr::null(),
            word_count: 0,
            push: std::ptr::null(),
            sampler: std::ptr::null(),
            bindings: Default::default(),
        };
        match op {
            bridge::Op::Clear(index) => cmd.groups[0] = *index as u32,
            bridge::Op::Run(d) => {
                let p = d.kernel.program;
                if d.views.len() != p.bindings.len() || p.bindings.len() > 17 {
                    return 0;
                }
                cmd.id = p.id;
                cmd.groups = d.groups;
                cmd.count = p.bindings.len() as u32;
                cmd.push_bytes = p.push_bytes;
                cmd.words = p.words.as_ptr();
                cmd.word_count = p.words.len();
                cmd.push = d.push.as_ptr();
                cmd.sampler = d.kernel.sampler.as_ptr();
                for ((b, &(slot, kind)), v) in
                    cmd.bindings.iter_mut().zip(&p.bindings).zip(&d.views)
                {
                    *b = Binding {
                        slot,
                        kind,
                        index: v.index as u32,
                        array: v.array as u32,
                    };
                }
            }
        }
        commands.push(cmd);
    }
    let result = consume(
        context,
        descriptions.as_ptr(),
        descriptions.len(),
        commands.as_ptr(),
        commands.len(),
    );
    worker.previous = ops;
    result
}
unsafe extern "C" {
    fn vkx_set_xefg_worker(
        create: unsafe extern "C" fn(u32, u32, u32, u32, u32, u32, u32, u32) -> *mut c_void,
        record: unsafe extern "C" fn(*mut c_void, *const [Prepare; 2], *mut c_void, Consume) -> i32,
        destroy: unsafe extern "C" fn(*mut c_void),
    );
}

pub fn verified(dir: &Path) -> bool {
    if !dir.is_absolute() {
        return false;
    }
    let dll = dir.join("libxess_fg.dll");
    let shaders = dir.join("xefg-vulkan.bin");
    if !dll
        .metadata()
        .is_ok_and(|m| m.is_file() && m.len() == 22957432)
        || !shaders
            .metadata()
            .is_ok_and(|m| m.is_file() && m.len() == 5365304)
    {
        return false;
    }
    match (std::fs::read(dll), std::fs::read(shaders)) {
        (Ok(d), Ok(s)) => nativ64_vkx::xefg::load(&d, &s, false).is_ok(),
        _ => false,
    }
}
pub fn configure(dir: &Path) -> Result<(), String> {
    if !verified(dir) {
        return Err("XeFG requires the pinned Intel DLL and Vulkan shader archive".into());
    }
    DIRECTORY
        .set(dir.canonicalize().map_err(|e| e.to_string())?)
        .map_err(|_| "duplicate XeFG configuration")?;
    unsafe {
        vkx_set_xefg_worker(create, record, destroy);
    }
    Ok(())
}
