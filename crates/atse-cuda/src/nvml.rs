//! 12-29: the card's free memory with other programs counted. On Windows `cudaMemGetInfo` leaves them out: it said
//! 15,039 MiB with and without another program's 3 GB (measured on 12-29). The driver's own library (nvml.dll, part of
//! every NVIDIA driver) knows; one query takes a few microseconds. Elsewhere CUDA's number is right and this is not used.

use std::ffi::{c_char, c_int, c_void, CString};

#[repr(C)]
#[derive(Default)]
struct Memory {
    total: u64,
    free: u64,
    used: u64,
}

pub(crate) struct Nvml {
    memory: unsafe extern "C" fn(*mut c_void, *mut Memory) -> c_int,
    device: *mut c_void,
    _lib: libloading::Library,
}

// SAFETY: NVML is thread-safe; the device handle is an opaque id that stays valid while the library is loaded.
unsafe impl Send for Nvml {}
unsafe impl Sync for Nvml {}

impl Nvml {
    /// The card at a PCI address. None: not Windows, no library, no such card, or ATSE_VRAM_TRUE=0.
    pub(crate) fn open(bus: i32, dev: i32) -> Option<Nvml> {
        if !cfg!(windows) || std::env::var("ATSE_VRAM_TRUE").is_ok_and(|v| v.trim() == "0") {
            return None;
        }
        // the full path: never a file of the same name from the current folder
        let path = std::path::Path::new(&std::env::var_os("SystemRoot")?).join("System32").join("nvml.dll");
        let id = CString::new(format!("00000000:{bus:02X}:{dev:02X}.0")).ok()?;
        // SAFETY: the signatures are those of nvml.h; nvmlInit is counted and never shut down here (the process ends it)
        unsafe {
            let lib = libloading::Library::new(path).ok()?;
            let init: unsafe extern "C" fn() -> c_int = *lib.get(b"nvmlInit_v2\0").ok()?;
            let find: unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int = *lib.get(b"nvmlDeviceGetHandleByPciBusId_v2\0").ok()?;
            let memory: unsafe extern "C" fn(*mut c_void, *mut Memory) -> c_int = *lib.get(b"nvmlDeviceGetMemoryInfo\0").ok()?;
            let mut device = std::ptr::null_mut();
            (init() == 0 && find(id.as_ptr(), &mut device) == 0).then_some(Nvml { memory, device, _lib: lib })
        }
    }

    pub(crate) fn free(&self) -> Option<u64> {
        let mut m = Memory::default();
        // SAFETY: a valid handle and a struct laid out as nvmlMemory_t
        (unsafe { (self.memory)(self.device, &mut m) } == 0).then_some(m.free)
    }
}
