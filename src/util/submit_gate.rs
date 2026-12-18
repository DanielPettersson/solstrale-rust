//! Lets a thread hold off the library's queue submissions.
//!
//! `Surface::configure` waits for the GPU to go idle and fails with a validation
//! error if anything is submitted to the device meanwhile. An application that
//! shares its device with the ray tracer holds submissions while it may
//! configure a surface.

use std::cell::Cell;
use std::sync::{PoisonError, RwLock, RwLockWriteGuard};

static GATE: RwLock<()> = RwLock::new(());

thread_local! {
    static HOLDING: Cell<bool> = const { Cell::new(false) };
}

/// Submissions by other threads wait until this is dropped
pub struct SubmissionsHeld {
    guard: Option<RwLockWriteGuard<'static, ()>>,
}

impl Drop for SubmissionsHeld {
    fn drop(&mut self) {
        if self.guard.take().is_some() {
            HOLDING.set(false);
        }
    }
}

/// Waits for submissions in progress to be made, then holds off new ones from
/// other threads until the returned guard is dropped. The holding thread itself
/// can still submit, and can hold again without blocking.
pub fn hold_submissions() -> SubmissionsHeld {
    if HOLDING.get() {
        return SubmissionsHeld { guard: None };
    }
    let guard = GATE.write().unwrap_or_else(PoisonError::into_inner);
    HOLDING.set(true);
    SubmissionsHeld { guard: Some(guard) }
}

/// [`wgpu::Queue::submit`], waiting while another thread holds submissions
pub fn submit<I: IntoIterator<Item = wgpu::CommandBuffer>>(
    queue: &wgpu::Queue,
    command_buffers: I,
) -> wgpu::SubmissionIndex {
    if HOLDING.get() {
        return queue.submit(command_buffers);
    }
    let _guard = GATE.read().unwrap_or_else(PoisonError::into_inner);
    queue.submit(command_buffers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn holding_blocks_other_threads_until_dropped() {
        let held = hold_submissions();
        let (sender, receiver) = channel();
        let other = thread::spawn(move || {
            let _read = GATE.read().unwrap();
            sender.send(()).unwrap();
        });
        assert!(receiver.recv_timeout(Duration::from_millis(100)).is_err());
        drop(held);
        receiver.recv_timeout(Duration::from_secs(5)).unwrap();
        other.join().unwrap();
    }

    #[test]
    fn holding_again_on_the_same_thread_does_not_block() {
        let outer = hold_submissions();
        let inner = hold_submissions();
        drop(inner);
        assert!(HOLDING.get());
        drop(outer);
        assert!(!HOLDING.get());
    }
}
