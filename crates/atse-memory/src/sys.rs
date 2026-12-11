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

#[cfg(not(any(windows, target_os = "linux")))]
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
