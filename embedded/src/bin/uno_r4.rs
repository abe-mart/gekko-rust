//! Firmware for an emulated Arduino Uno R4: the controller behind the serial port of QEMU's
//! `mps2-an386` board, whose Cortex-M4F has the R4's instruction set. `memory.x` gives the
//! program the R4's memory sizes. The board's own peripherals differ, so on a real R4 the serial
//! port, clock and start-up code come from elsewhere; the controller is unchanged.
//!
//! No heap: the controller is a `static`, the rest is stack, whose deepest use is measured by
//! filling it with a pattern at start-up.
#![no_std]
#![no_main]

use core::fmt::Write;
use core::ptr::{addr_of, addr_of_mut, read_volatile, write_volatile};
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};
use cortex_m::peripheral::syst::SystClkSource;
use cortex_m_rt::{entry, exception};
use gekko_rs_embedded::{controller::Controller, handle, LINE};

/// UART0 of the MPS2 board (Arm CMSDK APB UART: DATA, STATE, CTRL, INTSTATUS, BAUDDIV).
struct Uart;

impl Uart {
    const BASE: *mut u32 = 0x4000_4000 as *mut u32;

    fn init() {
        // SAFETY: BASE is the UART's register block on this board; single-threaded access.
        unsafe {
            write_volatile(Self::BASE.add(4), 16);
            write_volatile(Self::BASE.add(2), 3);
        }
    }

    fn read(&self) -> u8 {
        // SAFETY: as in `init`.
        unsafe {
            while read_volatile(Self::BASE.add(1)) & 2 == 0 {}
            read_volatile(Self::BASE) as u8
        }
    }
}

impl Write for Uart {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        for b in s.bytes() {
            // SAFETY: as in `init`.
            unsafe {
                while read_volatile(Self::BASE.add(1)) & 1 != 0 {}
                write_volatile(Self::BASE, u32::from(b));
            }
        }
        Ok(())
    }
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    let _ = writeln!(Uart, "panic: {info}");
    loop {}
}

static WRAPS: AtomicU32 = AtomicU32::new(0);

#[exception]
fn SysTick() {
    WRAPS.fetch_add(1, Relaxed);
}

const RELOAD: u32 = 0x00ff_ffff;

/// Timer ticks since start-up. Under `-icount` the emulated clock advances with the number of
/// instructions executed.
fn ticks() -> u64 {
    loop {
        let w = WRAPS.load(Relaxed);
        let c = cortex_m::peripheral::SYST::get_current();
        if WRAPS.load(Relaxed) == w {
            return u64::from(w) * u64::from(RELOAD + 1) + u64::from(RELOAD - c);
        }
    }
}

const PATTERN: u32 = 0xa5a5_5a5a;

extern "C" {
    static mut __ebss: u32;
    static mut _stack_start: u32;
}

/// Fill the unused stack with a pattern. Inlined so that nothing below its own frame is live.
#[inline(always)]
fn paint_stack() {
    let sp = cortex_m::register::msp::read() - 64;
    let mut p = addr_of_mut!(__ebss);
    while (p as u32) < sp {
        // SAFETY: [__ebss, sp) is RAM that nothing uses: there is no heap, and the stack grows
        // down towards it from `sp`.
        unsafe {
            write_volatile(p, PATTERN);
            p = p.add(1);
        }
    }
}

/// `(deepest stack use so far, stack space available)` in bytes.
fn stack_use() -> (u32, u32) {
    let bottom = addr_of!(__ebss) as u32;
    let top = addr_of!(_stack_start) as u32;
    let mut p = bottom as *const u32;
    // SAFETY: reads within RAM.
    while (p as u32) < top && unsafe { read_volatile(p) } == PATTERN {
        p = unsafe { p.add(1) };
    }
    (top - p as u32, top - bottom)
}

#[entry]
fn main() -> ! {
    // First in the function: `entry` turns this into a `&'static mut`.
    static mut CONTROLLER: Controller = Controller::new();
    paint_stack();
    let mut cp = cortex_m::Peripherals::take().unwrap();
    cp.SYST.set_clock_source(SystClkSource::Core);
    cp.SYST.set_reload(RELOAD);
    cp.SYST.clear_current();
    cp.SYST.enable_interrupt();
    cp.SYST.enable_counter();
    Uart::init();
    while cortex_m::peripheral::SYST::get_current() == 0 {} // first reload
                                                            // Instructions per tick, in 1/256, from a loop of known length.
    const PASSES: u32 = 1_000_000;
    let t = ticks();
    // SAFETY: only counts a register down.
    unsafe {
        core::arch::asm!("2:", "subs {n}, #1", "bne 2b", n = inout(reg) PASSES => _);
    }
    let scale = (u64::from(PASSES) * 2 * 256 / (ticks() - t).max(1)) as u32;

    let mut line = [0u8; LINE + 2];
    loop {
        let mut n = 0;
        let mut fits = true;
        loop {
            match Uart.read() {
                b'\n' => break,
                b if n < line.len() => {
                    line[n] = b;
                    n += 1;
                }
                _ => fits = false,
            }
        }
        let text = core::str::from_utf8(&line[..n]).unwrap_or("");
        if text == "M" && fits {
            let (used, available) = stack_use();
            let size = core::mem::size_of::<Controller>();
            let _ = writeln!(Uart, "{size} {used} {available}");
            continue;
        }
        let text = if fits { text } else { "" };
        let _ = handle(CONTROLLER, text, &mut Uart, |f| {
            let t = ticks();
            let r = f();
            let dt = ticks() - t;
            (r, (dt * u64::from(scale) / 256) as u32)
        });
    }
}
