use std::time::{Duration, Instant};

use lazy_static::lazy_static;
use parking_lot::RwLock;

lazy_static! {
    static ref METRICS: RwLock<Metrics> = RwLock::new(Metrics { time_ms: 0 });
}

#[derive(Debug, Clone)]
struct Metrics {
    pub time_ms: u32,
}

pub fn set_time_ms(time_ms: u32) {
    let mut metrics = METRICS.write();
    metrics.time_ms = time_ms;
}

fn logger_thread(interval: Duration) {
    loop {
        std::thread::sleep(interval);
        let metrics = METRICS.read();
        println!("Time per step: {} ms", metrics.time_ms);
    }
}

pub fn start_logger(interval: Duration) {
    std::thread::spawn(move || {
        logger_thread(interval);
    });
}

pub struct ClockGuard {
    instant: Instant,
}

impl Drop for ClockGuard {
    fn drop(&mut self) {
        let elapsed = self.instant.elapsed();
        let time_ms = elapsed.as_millis() as u32;
        set_time_ms(time_ms);
    }
}

pub fn start_clock() -> ClockGuard {
    ClockGuard {
        instant: Instant::now(),
    }
}
