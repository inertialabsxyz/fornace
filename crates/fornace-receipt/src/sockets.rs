//! The socket check: how many sockets the process has open during a
//! generation.
//!
//! This is a statement by the engine about itself. It does not see a socket
//! that opens and closes between two counts, or a socket of another process
//! that this process talks to by another way (a pipe, shared memory, a Mach
//! port). A changed engine can write any value.

use std::io;
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::thread::JoinHandle;
use std::time::Duration;

/// The time between two counts.
pub const INTERVAL: Duration = Duration::from_millis(10);

/// The result of the socket check of one generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SocketCheck {
    /// The number of counts.
    pub counts: u64,
    /// The most open sockets in one count. Sockets of each type count, also
    /// the ones that the process got from its parent.
    pub max_open: u64,
}

impl SocketCheck {
    fn add(&mut self, open: u64) {
        self.counts += 1;
        self.max_open = self.max_open.max(open);
    }
}

/// Counts the sockets in a thread, from [`Monitor::start`] to
/// [`Monitor::stop`].
pub struct Monitor {
    stop: Sender<()>,
    thread: JoinHandle<io::Result<SocketCheck>>,
}

impl Monitor {
    /// Counts once before it returns.
    pub fn start() -> io::Result<Self> {
        let mut check = SocketCheck {
            counts: 0,
            max_open: 0,
        };
        check.add(open_sockets()?);
        let (stop, stopped) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("sockets".into())
            .spawn(move || {
                while stopped.recv_timeout(INTERVAL) == Err(RecvTimeoutError::Timeout) {
                    check.add(open_sockets()?);
                }
                check.add(open_sockets()?);
                Ok(check)
            })?;
        Ok(Monitor { stop, thread })
    }

    /// Counts one last time. An error in any count is an error here.
    pub fn stop(self) -> io::Result<SocketCheck> {
        // The thread is gone if a count failed. Then `join` has the error.
        let _ = self.stop.send(());
        self.thread
            .join()
            .expect("the socket thread does not panic")
    }
}

/// The open sockets of this process, of each type.
#[cfg(target_os = "macos")]
pub fn open_sockets() -> io::Result<u64> {
    use std::ffi::{c_int, c_void};

    // <sys/proc_info.h>
    const PROC_PIDLISTFDS: c_int = 1;
    const PROX_FDTYPE_SOCKET: u32 = 2;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ProcFdInfo {
        fd: i32,
        kind: u32,
    }
    const SIZE: usize = size_of::<ProcFdInfo>();

    unsafe extern "C" {
        fn proc_pidinfo(
            pid: c_int,
            flavor: c_int,
            arg: u64,
            buffer: *mut c_void,
            size: c_int,
        ) -> c_int;
    }

    let pid = std::process::id() as c_int;
    let mut capacity = 256;
    loop {
        let mut fds = vec![ProcFdInfo { fd: 0, kind: 0 }; capacity];
        // SAFETY: the buffer holds `capacity * SIZE` bytes, and any bytes
        // are a valid `ProcFdInfo`.
        let bytes = unsafe {
            proc_pidinfo(
                pid,
                PROC_PIDLISTFDS,
                0,
                fds.as_mut_ptr().cast(),
                (capacity * SIZE) as c_int,
            )
        };
        if bytes <= 0 {
            return Err(io::Error::last_os_error());
        }
        let n = bytes as usize / SIZE;
        // A full buffer can be a cut list.
        if n == capacity {
            capacity *= 2;
            continue;
        }
        let sockets = fds[..n].iter().filter(|f| f.kind == PROX_FDTYPE_SOCKET);
        return Ok(sockets.count() as u64);
    }
}

/// The open sockets of this process, of each type.
#[cfg(target_os = "linux")]
pub fn open_sockets() -> io::Result<u64> {
    let mut n = 0;
    for entry in std::fs::read_dir("/proc/self/fd")? {
        // The entry can be a file that closed after the list was made.
        match std::fs::read_link(entry?.path()) {
            Ok(target) if target.to_string_lossy().starts_with("socket:") => n += 1,
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }
    Ok(n)
}

/// The open sockets of this process, of each type.
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn open_sockets() -> io::Result<u64> {
    Err(io::Error::from(io::ErrorKind::Unsupported))
}
