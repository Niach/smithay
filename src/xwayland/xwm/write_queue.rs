//! The window manager's writes to its X server, off the compositor's thread.
//!
//! x11rb writes a request when it is sent (or flushed) and, when the
//! socket is full because the server does not read (it is stopped, hung,
//! busy), waits until it can. The window manager sends from the
//! compositor's thread, so a server that stops reading would stop the
//! compositor with it once the socket's buffer is full.
//!
//! [`QueuedStream`] is the connection's stream: a write never waits; its
//! bytes (and file descriptors) join a queue that a writer thread of its
//! own puts on the socket, in order, as the server takes them. Reads go to
//! the socket directly, as before. The queue has no bound: a server that
//! stops reading for good holds what was sent to it until it reads again
//! or the window manager goes (it is never cut off for being slow); it is
//! logged once it holds more than [`QUEUED_WARNING`].

use std::{
    collections::VecDeque,
    io::{self, IoSlice},
    os::unix::{io::AsFd, net::UnixStream},
    sync::{Arc, Condvar, Mutex},
    time::Duration,
};

use rustix::event::{PollFd, PollFlags, Timespec};
use x11rb::{
    rust_connection::{DefaultStream, PollMode, Stream},
    utils::RawFdContainer,
};

/// What the queue may hold before it is logged (once per stretch it is
/// not empty).
pub const QUEUED_WARNING: usize = 4 * 1024 * 1024;

/// How often a writer that waits for the socket checks whether its stream
/// is gone.
const CHECK: Duration = Duration::from_millis(200);

#[derive(Default)]
struct Queue {
    chunks: VecDeque<(Vec<u8>, Vec<RawFdContainer>)>,
    bytes: usize,
    warned: bool,
    /// The stream was dropped: the writer puts what it can on the socket
    /// without waiting, then ends.
    closed: bool,
    /// The socket failed; every later write fails with it.
    failed: Option<io::ErrorKind>,
}

struct Shared {
    queue: Mutex<Queue>,
    wake: Condvar,
}

/// The connection's stream: writes queue up for the writer thread, reads
/// read the socket.
pub struct QueuedStream {
    reader: DefaultStream,
    shared: Arc<Shared>,
}

impl std::fmt::Debug for QueuedStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueuedStream").finish_non_exhaustive()
    }
}

impl QueuedStream {
    /// The stream over `socket`, with its writer thread.
    pub fn new(socket: UnixStream) -> io::Result<Self> {
        let writer = DefaultStream::from_unix_stream(socket.try_clone()?)?.0;
        let reader = DefaultStream::from_unix_stream(socket)?.0;
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue::default()),
            wake: Condvar::new(),
        });
        let theirs = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("xwm-writer".into())
            .spawn(move || run(writer, theirs))?;
        Ok(Self { reader, shared })
    }

    /// What waits in the queue now, in bytes.
    pub fn queued(&self) -> usize {
        self.shared.queue.lock().unwrap().bytes
    }
}

impl Drop for QueuedStream {
    fn drop(&mut self) {
        self.shared.queue.lock().unwrap().closed = true;
        self.shared.wake.notify_one();
    }
}

impl Stream for QueuedStream {
    fn poll(&self, mode: PollMode) -> io::Result<()> {
        match mode {
            PollMode::Readable => self.reader.poll(PollMode::Readable),
            // A write never waits: the stream is always writable.
            PollMode::Writable | PollMode::ReadAndWritable => Ok(()),
        }
    }

    fn read(&self, buf: &mut [u8], fd_storage: &mut Vec<RawFdContainer>) -> io::Result<usize> {
        self.reader.read(buf, fd_storage)
    }

    fn write(&self, buf: &[u8], fds: &mut Vec<RawFdContainer>) -> io::Result<usize> {
        self.write_vectored(&[IoSlice::new(buf)], fds)
    }

    fn write_vectored(&self, bufs: &[IoSlice<'_>], fds: &mut Vec<RawFdContainer>) -> io::Result<usize> {
        let mut queue = self.shared.queue.lock().unwrap();
        if let Some(kind) = queue.failed {
            return Err(io::Error::new(kind, "the X server's socket failed"));
        }
        let bytes: Vec<u8> = bufs.iter().flat_map(|buf| buf.iter().copied()).collect();
        let len = bytes.len();
        queue.bytes += len;
        queue.chunks.push_back((bytes, std::mem::take(fds)));
        if queue.bytes > QUEUED_WARNING && !queue.warned {
            queue.warned = true;
            tracing::warn!(
                queued = queue.bytes,
                "X server is not reading its window manager's requests: they wait in the window manager's queue"
            );
        }
        drop(queue);
        self.shared.wake.notify_one();
        Ok(len)
    }
}

/// Waits up to [`CHECK`] for the socket to take more.
fn wait_writable(stream: &DefaultStream) -> io::Result<()> {
    let fd = stream.as_fd();
    let mut fds = [PollFd::new(&fd, PollFlags::OUT)];
    let timeout = Timespec {
        tv_sec: 0,
        tv_nsec: CHECK.as_nanos() as _,
    };
    match rustix::event::poll(&mut fds, Some(&timeout)) {
        Ok(_) | Err(rustix::io::Errno::INTR) => Ok(()),
        Err(err) => Err(err.into()),
    }
}

fn run(stream: DefaultStream, shared: Arc<Shared>) {
    loop {
        let (bytes, mut fds, closed) = {
            let mut queue = shared.queue.lock().unwrap();
            while queue.chunks.is_empty() && !queue.closed {
                queue = shared.wake.wait(queue).unwrap();
            }
            match queue.chunks.pop_front() {
                Some((bytes, fds)) => (bytes, fds, queue.closed),
                None => return,
            }
        };
        let mut written = 0;
        let result = loop {
            if written == bytes.len() && fds.is_empty() {
                break Ok(());
            }
            match stream.write(&bytes[written..], &mut fds) {
                Ok(0) if written < bytes.len() => break Err(io::ErrorKind::WriteZero.into()),
                Ok(n) => written += n,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    // A stream that is gone does not wait for its server.
                    if closed || shared.queue.lock().unwrap().closed {
                        return;
                    }
                    if let Err(err) = wait_writable(&stream) {
                        break Err(err);
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => break Err(err),
            }
        };
        let mut queue = shared.queue.lock().unwrap();
        queue.bytes -= bytes.len();
        if queue.bytes == 0 {
            if queue.warned {
                tracing::info!("X server reads its window manager's requests again");
            }
            queue.warned = false;
        }
        if let Err(err) = result {
            tracing::debug!(?err, "X server's socket failed: the window manager's writes end");
            queue.failed = Some(err.kind());
            queue.chunks.clear();
            queue.bytes = 0;
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn writes_to_a_socket_nobody_reads_never_wait_and_arrive_in_order() {
        let (ours, mut theirs) = UnixStream::pair().unwrap();
        let stream = QueuedStream::new(ours).unwrap();
        // Far more than a socket buffer holds.
        let chunk = vec![7u8; 64 * 1024];
        let start = std::time::Instant::now();
        for i in 0..64u8 {
            let mut chunk = chunk.clone();
            chunk[0] = i;
            assert_eq!(stream.write(&chunk, &mut Vec::new()).unwrap(), chunk.len());
        }
        assert!(start.elapsed() < Duration::from_secs(2), "a write waited");
        assert!(stream.queued() > 0);
        let mut buf = vec![0u8; 64 * 1024];
        for i in 0..64u8 {
            theirs.read_exact(&mut buf).unwrap();
            assert_eq!(buf[0], i);
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while stream.queued() > 0 {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn a_dropped_stream_lets_its_writer_go_while_the_server_does_not_read() {
        let (ours, theirs) = UnixStream::pair().unwrap();
        let probe = ours.try_clone().unwrap();
        let stream = QueuedStream::new(ours).unwrap();
        for _ in 0..64 {
            stream.write(&vec![0u8; 64 * 1024], &mut Vec::new()).unwrap();
        }
        drop(stream);
        drop(probe);
        // Once the writer is gone, nothing holds our end: the peer reads
        // to the end of the stream.
        theirs.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut theirs = theirs;
        let mut sink = Vec::new();
        theirs.read_to_end(&mut sink).unwrap();
    }

    #[test]
    fn a_failed_socket_fails_later_writes() {
        let (ours, theirs) = UnixStream::pair().unwrap();
        let stream = QueuedStream::new(ours).unwrap();
        drop(theirs);
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while stream.write(b"x", &mut Vec::new()).is_ok() {
            assert!(std::time::Instant::now() < deadline, "writes kept succeeding");
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}
