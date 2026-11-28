//! Exclusive lockfile over the shared physical NPU device, used by every
//! NPU-touching backend (previously duplicated in `generate_5li3` and
//! `generate_l30`; consolidated here). Mirrors `l30_run_npu.py`'s
//! `acquire_lock`/`release_lock`: create-exclusive with retry, a 30-minute
//! acquire timeout, and release on `Drop`. A lock whose recorded owner pid no
//! longer exists is removed at once; the ~40-minute age rule remains as a
//! fallback for pid reuse or an unreadable file. A heartbeat keeps long
//! benchmark suites from appearing stale.

use std::io::Write;
use std::{path::PathBuf, sync::mpsc, thread::JoinHandle, time::Duration};

pub struct NpuLock {
    path: PathBuf,
    owner: String,
    stop: mpsc::Sender<()>,
    heartbeat: Option<JoinHandle<()>>,
}

impl NpuLock {
    /// Fake backends must not contend with hardware sessions or mutate the
    /// process-wide PHLEGM_NPU_LOCK environment variable while tests run.
    #[cfg(test)]
    pub(crate) fn for_test(path: PathBuf) -> Self {
        std::fs::write(&path, std::process::id().to_string()).unwrap();
        Self::start(path, Duration::from_secs(60))
    }

    // One lockfile per machine: every process that drives the NPU must agree on it.
    fn path() -> std::path::PathBuf {
        std::env::var_os("PHLEGM_NPU_LOCK")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("phlegm-npu.lock"))
    }

    const STALE_SECS: u64 = 40 * 60;
    const TIMEOUT_SECS: u64 = 30 * 60;

    pub fn acquire(tag: &str) -> Result<NpuLock, String> {
        let path_buf = Self::path();
        let path = path_buf.as_path();
        let start = std::time::Instant::now();
        loop {
            match std::fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(path)
            {
                Ok(mut f) => {
                    if let Err(e) = write!(f, "{}", std::process::id()).and_then(|_| f.flush()) {
                        let _ = std::fs::remove_file(path);
                        return Err(format!("writing NPU lock: {e}"));
                    }
                    return Ok(Self::start(path_buf, Duration::from_secs(60)));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if let Some(pid) = Self::dead_owner(path) {
                        eprintln!("{tag}: removing NPU lock of dead pid {pid}");
                        // Re-read just before removing so a live process that took the
                        // lock in between is left alone (narrows, not closes, the race).
                        if Self::dead_owner(path) == Some(pid) {
                            let _ = std::fs::remove_file(path);
                        }
                        continue;
                    }
                    if let Ok(meta) = std::fs::metadata(path) {
                        if let Ok(age) = meta.modified().and_then(|m| {
                            m.elapsed()
                                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
                        }) {
                            if age.as_secs() > Self::STALE_SECS {
                                eprintln!(
                                    "{tag}: removing stale NPU lock (age {}s)",
                                    age.as_secs()
                                );
                                let _ = std::fs::remove_file(path);
                                continue;
                            }
                        }
                    }
                    if start.elapsed().as_secs() > Self::TIMEOUT_SECS {
                        return Err(
                            "could not acquire NPU lock: timed out (device busy)".to_string()
                        );
                    }
                    eprintln!("{tag}: NPU busy (lock held) -- waiting...");
                    std::thread::sleep(std::time::Duration::from_secs(5));
                }
                Err(e) => return Err(format!("acquire NPU lock: {e}")),
            }
        }
    }

    /// The pid recorded in the lock, if it parses and no such process exists.
    /// Returns None (keep waiting / fall back to the age rule) when the file is
    /// unreadable, holds no pid, or liveness can't be checked (no `/proc`).
    fn dead_owner(path: &std::path::Path) -> Option<u32> {
        let pid: u32 = std::fs::read_to_string(path).ok()?.trim().parse().ok()?;
        if pid == 0 {
            return None;
        }
        #[cfg(windows)]
        return (!windows_process_alive(pid)?).then_some(pid);
        #[cfg(not(windows))]
        {
            if !std::path::Path::new("/proc/self").exists() {
                return None;
            }
            (!std::path::Path::new(&format!("/proc/{pid}")).exists()).then_some(pid)
        }
    }

    #[cfg(test)]
    const IMPOSSIBLE_PID: &'static str = if cfg!(windows) { "4294967291" } else { "4194305" };

    fn start(path: PathBuf, interval: Duration) -> Self {
        let owner = std::process::id().to_string();
        let (stop, receiver) = mpsc::channel();
        let lease_path = path.clone();
        let lease_owner = owner.clone();
        let heartbeat = std::thread::spawn(move || {
            while let Err(mpsc::RecvTimeoutError::Timeout) = receiver.recv_timeout(interval) {
                if std::fs::read_to_string(&lease_path).ok().as_ref() != Some(&lease_owner) {
                    break;
                }
                let renewed = std::fs::OpenOptions::new()
                    .write(true)
                    .open(&lease_path)
                    .and_then(|mut f| f.write_all(lease_owner.as_bytes()).and_then(|_| f.flush()));
                if renewed.is_err() {
                    break;
                }
            }
        });
        Self {
            path,
            owner,
            stop,
            heartbeat: Some(heartbeat),
        }
    }

    pub fn ensure_held(&self) -> Result<(), String> {
        if std::fs::read_to_string(&self.path).ok().as_ref() != Some(&self.owner) {
            return Err("NPU lock ownership was lost; discard the run".into());
        }
        Ok(())
    }
}

impl Drop for NpuLock {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(worker) = self.heartbeat.take() {
            let _ = worker.join();
        }
        if self.ensure_held().is_ok() {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

// None when Windows cannot say, so the caller falls back to the age rule.
#[cfg(windows)]
fn windows_process_alive(pid: u32) -> Option<bool> {
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const STILL_ACTIVE: u32 = 259;
    const ERROR_ACCESS_DENIED: u32 = 5;
    const ERROR_INVALID_PARAMETER: u32 = 87;
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut core::ffi::c_void;
        fn GetExitCodeProcess(process: *mut core::ffi::c_void, code: *mut u32) -> i32;
        fn CloseHandle(handle: *mut core::ffi::c_void) -> i32;
        fn GetLastError() -> u32;
    }
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return match GetLastError() {
                ERROR_INVALID_PARAMETER => Some(false),
                ERROR_ACCESS_DENIED => Some(true),
                _ => None,
            };
        }
        let mut code = 0u32;
        let ok = GetExitCodeProcess(handle, &mut code);
        CloseHandle(handle);
        (ok != 0).then_some(code == STILL_ACTIVE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    fn fixture() -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/bench-lock-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!(
            "{}.lock",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, std::process::id().to_string()).unwrap();
        path
    }

    #[test]
    fn heartbeat_renews_old_lock_and_drop_releases_it() {
        let path = fixture();
        let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.set_times(std::fs::FileTimes::new().set_modified(UNIX_EPOCH))
            .unwrap();
        drop(file);
        let lock = NpuLock::start(path.clone(), Duration::from_millis(10));
        let start = Instant::now();
        while std::fs::metadata(&path).unwrap().modified().unwrap() == UNIX_EPOCH {
            assert!(
                start.elapsed() < Duration::from_secs(2),
                "heartbeat did not renew lease"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        lock.ensure_held().unwrap();
        drop(lock);
        assert!(!path.exists());
    }

    #[test]
    fn dead_owner_lock_is_detected_and_live_or_unreadable_is_not() {
        let path = fixture();
        // Our own pid is alive.
        assert_eq!(NpuLock::dead_owner(&path), None);
        // No process can have this pid on Linux (above pid_max) or Windows (not a multiple of 4).
        std::fs::write(&path, NpuLock::IMPOSSIBLE_PID).unwrap();
        assert_eq!(NpuLock::dead_owner(&path), NpuLock::IMPOSSIBLE_PID.parse().ok());
        // Garbage falls back to the age rule.
        std::fs::write(&path, "not a pid").unwrap();
        assert_eq!(NpuLock::dead_owner(&path), None);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(NpuLock::dead_owner(&path), None);
    }

    #[test]
    fn exited_process_is_a_dead_owner() {
        let path = fixture();
        let mut child = if cfg!(windows) {
            std::process::Command::new("cmd").args(["/c", "exit"]).spawn().unwrap()
        } else {
            std::process::Command::new("true").spawn().unwrap()
        };
        let pid = child.id();
        child.wait().unwrap();
        drop(child);
        std::fs::write(&path, pid.to_string()).unwrap();
        assert_eq!(NpuLock::dead_owner(&path), Some(pid));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn acquire_takes_over_a_dead_owners_lock_at_once() {
        let path = fixture();
        std::fs::write(&path, NpuLock::IMPOSSIBLE_PID).unwrap();
        std::env::set_var("PHLEGM_NPU_LOCK", &path);
        let start = Instant::now();
        let lock = NpuLock::acquire("test").unwrap();
        std::env::remove_var("PHLEGM_NPU_LOCK");
        assert!(start.elapsed() < Duration::from_secs(2));
        lock.ensure_held().unwrap();
        drop(lock);
        assert!(!path.exists());
    }

    #[test]
    fn lost_lock_is_reported_and_another_owner_is_not_deleted() {
        let path = fixture();
        let lock = NpuLock::start(path.clone(), Duration::from_secs(60));
        std::fs::write(&path, "another owner").unwrap();
        assert!(lock.ensure_held().is_err());
        drop(lock);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "another owner");
    }
}
