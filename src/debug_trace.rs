//! Opt-in one-shot debugger stops for the modular-demo example.

#[cfg(all(debug_assertions, windows))]
pub fn stop(stage: usize) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "system" {
        fn IsDebuggerPresent() -> i32;
        fn DebugBreak();
    }
    if std::env::var_os("TRACE_NEW_ITEM").is_some()
        && unsafe { IsDebuggerPresent() != 0 }
        && SEEN.fetch_or(1 << stage, Ordering::Relaxed) & (1 << stage) == 0
    {
        // The debugger stops here; select the caller stack frame to inspect data.
        unsafe { DebugBreak() };
    }
}

#[cfg(not(all(debug_assertions, windows)))]
pub fn stop(_stage: usize) {}
