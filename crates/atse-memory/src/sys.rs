//! System memory monitoring (physical RAM total / available).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SystemMemory {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

/// Current system memory, or `None` if the platform query fails.
pub fn system_memory() -> Option<SystemMemory> {
    imp::query()
}

#[cfg(windows)]
mod imp {
    use super::SystemMemory;
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    pub fn query() -> Option<SystemMemory> {
        let mut s = MEMORYSTATUSEX { dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32, ..unsafe { std::mem::zeroed() } };
        // SAFETY: `s` is a properly sized, initialized MEMORYSTATUSEX with
        // dwLength set, as the API requires; the call only writes into it.
        let ok = unsafe { GlobalMemoryStatusEx(&mut s) };
        (ok != 0).then_some(SystemMemory { total_bytes: s.ullTotalPhys, available_bytes: s.ullAvailPhys })
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use super::SystemMemory;

    pub fn query() -> Option<SystemMemory> {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let field = |name: &str| {
            text.lines()
                .find(|l| l.starts_with(name))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
                .map(|kib| kib * 1024)
        };
        Some(SystemMemory { total_bytes: field("MemTotal:")?, available_bytes: field("MemAvailable:")? })
    }
}

/// macOS (2026-12-16): total from sysctl hw.memsize; available = free + inactive + speculative pages (as `vm_stat`
/// and Activity Monitor count reclaimable memory) from host_statistics64, in units of the VM page size.
#[cfg(target_os = "macos")]
mod imp {
    use super::SystemMemory;
    use std::ffi::{c_char, c_int, c_void};

    #[repr(C, align(8))]
    #[derive(Default)]
    struct VmStatistics64 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }

    const HOST_VM_INFO64: c_int = 4;

    extern "C" {
        fn sysctlbyname(name: *const c_char, oldp: *mut c_void, oldlenp: *mut usize, newp: *mut c_void, newlen: usize)
                        -> c_int;
        fn mach_host_self() -> u32;
        fn host_statistics64(host: u32, flavor: c_int, info: *mut c_int, count: *mut u32) -> c_int;
        fn getpagesize() -> c_int;
    }

    pub fn query() -> Option<SystemMemory> {
        let mut total = 0u64;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: hw.memsize is a u64; oldp / oldlenp point at one, the name is NUL-terminated
        let r = unsafe { sysctlbyname(b"hw.memsize\0".as_ptr().cast(), (&mut total as *mut u64).cast(), &mut len, std::ptr::null_mut(), 0) };
        if r != 0 || total == 0 {
            return None;
        }
        let mut vm = VmStatistics64::default();
        let mut count = (std::mem::size_of::<VmStatistics64>() / std::mem::size_of::<c_int>()) as u32;
        // SAFETY: vm is a vm_statistics64 sized `count` natural_t words, as HOST_VM_INFO64 requires
        let kr = unsafe { host_statistics64(mach_host_self(), HOST_VM_INFO64, (&mut vm as *mut VmStatistics64).cast(), &mut count) };
        // SAFETY: plain libc call
        let page = u64::try_from(unsafe { getpagesize() }).unwrap_or(4096);
        if kr != 0 {
            return None;
        }
        let avail = (u64::from(vm.free_count) + u64::from(vm.inactive_count) + u64::from(vm.speculative_count)) * page;
        Some(SystemMemory { total_bytes: total, available_bytes: avail.min(total) })
    }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
mod imp {
    pub fn query() -> Option<super::SystemMemory> {
        None
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn reports_plausible_values() {
        if let Some(m) = super::system_memory() {
            assert!(m.total_bytes > 256 << 20);
            assert!(m.available_bytes <= m.total_bytes);
        }
    }
}
