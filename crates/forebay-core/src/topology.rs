//! L3 cache domains: groups of CPUs sharing a last-level cache (a CCX/CCD on AMD, usually a whole
//! socket on Intel). Memory written on one domain and reused on another has to pull dirty lines across
//! the fabric, so buffer reuse is kept within a domain (see the arena's hot lists).
use std::sync::OnceLock;

struct Topology {
    /// CPU number -> domain index (dense, 0..domains).
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    cpu_domain: Vec<u16>,
    domains: usize,
    /// L3 size of one domain in bytes (0 when unknown).
    l3_bytes: usize,
}

fn topology() -> &'static Topology {
    static T: OnceLock<Topology> = OnceLock::new();
    T.get_or_init(detect)
}

#[cfg(target_os = "linux")]
fn detect() -> Topology {
    let read = |p: String| {
        std::fs::read_to_string(p)
            .ok()
            .map(|s| s.trim().to_string())
    };
    let mut ids: Vec<String> = Vec::new();
    let mut cpu_domain = Vec::new();
    let mut l3_bytes = 0;
    for cpu in 0.. {
        let base = format!("/sys/devices/system/cpu/cpu{cpu}");
        if !std::path::Path::new(&base).exists() {
            break;
        }
        // The level-3 cache entry; its shared_cpu_list identifies the domain.
        let l3 = (0..8)
            .map(|i| format!("{base}/cache/index{i}"))
            .find(|d| read(format!("{d}/level")).as_deref() == Some("3"));
        let key = l3
            .as_ref()
            .and_then(|d| read(format!("{d}/shared_cpu_list")))
            .unwrap_or_default();
        if l3_bytes == 0
            && let Some(sz) = l3.as_ref().and_then(|d| read(format!("{d}/size")))
        {
            l3_bytes = parse_size(&sz);
        }
        let d = ids.iter().position(|k| *k == key).unwrap_or_else(|| {
            ids.push(key);
            ids.len() - 1
        });
        cpu_domain.push(d as u16);
    }
    Topology {
        domains: ids.len().max(1),
        cpu_domain,
        l3_bytes,
    }
}

#[cfg(not(target_os = "linux"))]
fn detect() -> Topology {
    Topology {
        cpu_domain: Vec::new(),
        domains: 1,
        l3_bytes: 0,
    }
}

/// "16384K" / "32M" / "1048576" -> bytes.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_size(s: &str) -> usize {
    let (num, mul) = match s.chars().last() {
        Some('K') => (&s[..s.len() - 1], 1 << 10),
        Some('M') => (&s[..s.len() - 1], 1 << 20),
        Some('G') => (&s[..s.len() - 1], 1 << 30),
        _ => (s, 1),
    };
    num.parse::<usize>().map_or(0, |n| n * mul)
}

/// Number of L3 cache domains on this machine (1 when unknown).
pub fn cache_domains() -> usize {
    topology().domains
}

/// L3 size of one domain in bytes (0 when unknown).
pub fn cache_domain_bytes() -> usize {
    topology().l3_bytes
}

/// The L3 domain of the CPU the calling thread is running on right now (0 when unknown). A hint:
/// the thread may migrate at any time.
pub fn current_cache_domain() -> usize {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: no preconditions; returns -1 on error.
        let cpu = unsafe { libc::sched_getcpu() };
        if cpu >= 0 {
            return topology()
                .cpu_domain
                .get(cpu as usize)
                .map_or(0, |&d| d as usize);
        }
    }
    0
}

/// The CPUs of the calling thread's L3 domain (empty when unknown).
pub fn current_cache_domain_cpus() -> Vec<usize> {
    let here = current_cache_domain();
    let cpus = topology().cpu_domain.iter().enumerate();
    cpus.filter_map(|(cpu, &d)| (d as usize == here).then_some(cpu))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_parse() {
        assert_eq!(parse_size("16384K"), 16 << 20);
        assert_eq!(parse_size("32M"), 32 << 20);
        assert_eq!(parse_size("512"), 512);
        assert_eq!(parse_size("junk"), 0);
    }

    #[test]
    fn current_domain_is_in_range() {
        assert!(current_cache_domain() < cache_domains());
        if cfg!(target_os = "linux") {
            assert!(!current_cache_domain_cpus().is_empty());
        }
    }
}
