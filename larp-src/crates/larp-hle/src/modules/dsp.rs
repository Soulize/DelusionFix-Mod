//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Convolution blocks run on a small asynchronous worker pool.
//!
//! Mono 512- and 1024-sample convolution streams are computed on the CPU using
//! partitioned frequency-domain convolution with a radix-2 FFT.
//! Unsupported stream kinds, channel counts, or block sizes output silence.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;

mod convolution;
mod fft;

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

const BLOCK_512: usize = 512;
const BLOCK_SIZE: usize = 1024;
#[cfg(test)]
const FFT_SIZE: usize = 2048;
#[cfg(test)]
const IFFT_SCALE: f32 = 2.0 / (FFT_SIZE as f32);
const IR_SENTINEL: u32 = 0xFFFF_ACE1;

#[derive(Clone, Copy, Default)]
struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };

    #[inline]
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    fn mul_add_to(&self, rhs: Self, acc: &mut Self) {
        acc.re += self.re * rhs.re - self.im * rhs.im;
        acc.im += self.re * rhs.im + self.im * rhs.re;
    }
}

struct FftPlan {
    fft_size: usize,
    log2: u32,
    bit_rev: Vec<u16>,
    fwd_twiddles: Vec<Complex>,
    inv_twiddles: Vec<Complex>,
}

impl FftPlan {
    fn new(fft_size: usize, log2: u32) -> Self {
        let mut bit_rev = vec![0u16; fft_size];
        let shift = u16::BITS - log2;
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = (i as u16).reverse_bits() >> shift;
        }
        let mut fwd_twiddles = Vec::with_capacity(fft_size - 1);
        let mut inv_twiddles = Vec::with_capacity(fft_size - 1);
        for stage in 0..log2 {
            let half = 1usize << stage;
            let len = (half << 1) as f64;
            for k in 0..half {
                let angle = 2.0 * std::f64::consts::PI * (k as f64) / len;
                let (sin, cos) = angle.sin_cos();
                fwd_twiddles.push(Complex {
                    re: cos as f32,
                    im: -sin as f32,
                });
                inv_twiddles.push(Complex {
                    re: cos as f32,
                    im: sin as f32,
                });
            }
        }
        Self {
            fft_size,
            log2,
            bit_rev,
            fwd_twiddles,
            inv_twiddles,
        }
    }
}

fn fft_plan(block: usize) -> Option<&'static FftPlan> {
    static PLAN_1024: OnceLock<FftPlan> = OnceLock::new();
    static PLAN_2048: OnceLock<FftPlan> = OnceLock::new();
    match block {
        BLOCK_512 => Some(PLAN_1024.get_or_init(|| FftPlan::new(1024, 10))),
        BLOCK_SIZE => Some(PLAN_2048.get_or_init(|| FftPlan::new(2048, 11))),
        _ => None,
    }
}

/// In-place radix-2 DIT FFT (unnormalized for both forward and inverse).
fn fft(plan: &FftPlan, buf: &mut [Complex], inverse: bool) {
    let fft_size = plan.fft_size;
    for i in 0..fft_size {
        let j = plan.bit_rev[i] as usize;
        if i < j {
            buf.swap(i, j);
        }
    }
    let twiddles_all = if inverse {
        &plan.inv_twiddles
    } else {
        &plan.fwd_twiddles
    };
    for stage in 0..plan.log2 {
        let half = 1usize << stage;
        let step = half << 1;
        let twiddles = &twiddles_all[(half - 1)..(half - 1 + half)];
        for block_start in (0..fft_size).step_by(step) {
            for k in 0..half {
                let i0 = block_start + k;
                let i1 = i0 + half;
                let t = buf[i1].mul(twiddles[k]);
                let u = buf[i0];
                buf[i0] = Complex {
                    re: u.re + t.re,
                    im: u.im + t.im,
                };
                buf[i1] = Complex {
                    re: u.re - t.re,
                    im: u.im - t.im,
                };
            }
        }
    }
}

struct ConvolutionState {
    block: usize,
    ir_partitions: Vec<Complex>,
    num_partitions: usize,
    ring: Vec<Complex>,
    ring_head: usize,
    fft_buf: Vec<Complex>,
}

impl ConvolutionState {
    /// Parses a partitioned frequency-domain IR for mono 512- or 1024-sample convolution.
    fn from_desc(desc: &StreamDesc) -> Option<Self> {
        let (kind, frames, channels, ir_floats, ir) =
            (desc.kind, desc.frames, desc.channels, desc.ir_floats, desc.ir);
        let block = frames as usize;
        let plan = fft_plan(block)?;
        if kind != CONVOLUTION || channels != 1 || ir.is_null() {
            return None;
        }
        let fft_size = plan.fft_size;
        let half_bins = block;
        let mut num_partitions = (ir_floats as usize) / fft_size;
        if num_partitions == 0 {
            return None;
        }
        // SAFETY: `ir` is non-null and the title provides at least `ir_floats` f32 values.
        let ir_slice = unsafe { std::slice::from_raw_parts(ir, num_partitions * fft_size) };
        if ir_slice[(num_partitions - 1) * fft_size].to_bits() == IR_SENTINEL {
            num_partitions -= 1;
        }
        if num_partitions == 0 {
            return None;
        }
        let mut ir_partitions = Vec::with_capacity(num_partitions * half_bins);
        for p in 0..num_partitions {
            let part = &ir_slice[p * fft_size..(p + 1) * fft_size];
            for b in 0..half_bins {
                ir_partitions.push(Complex {
                    re: part[2 * b],
                    im: part[2 * b + 1],
                });
            }
        }
        Some(Self {
            block,
            ir_partitions,
            num_partitions,
            ring: vec![Complex::ZERO; num_partitions * half_bins],
            ring_head: 0,
            fft_buf: vec![Complex::ZERO; fft_size],
        })
    }

    fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        let block = self.block;
        let fft_size = 2 * block;
        let half_bins = block;
        let plan = fft_plan(block).expect("validated in ConvolutionState::from_desc");
        for i in 0..block {
            self.fft_buf[i] = Complex {
                re: input[i],
                im: 0.0,
            };
        }
        self.fft_buf[block..fft_size].fill(Complex::ZERO);

        fft(plan, &mut self.fft_buf, false);

        let head_offset = self.ring_head * half_bins;
        self.ring[head_offset..head_offset + half_bins]
            .copy_from_slice(&self.fft_buf[..half_bins]);

        self.fft_buf[..half_bins].fill(Complex::ZERO);
        for k in 0..self.num_partitions {
            let slot = (self.ring_head + self.num_partitions - k) % self.num_partitions;
            let x_part = &self.ring[slot * half_bins..(slot + 1) * half_bins];
            let ir_part = &self.ir_partitions[k * half_bins..(k + 1) * half_bins];
            for b in 0..half_bins {
                x_part[b].mul_add_to(ir_part[b], &mut self.fft_buf[b]);
            }
        }

        self.ring_head = (self.ring_head + 1) % self.num_partitions;

        self.fft_buf[half_bins] = Complex::ZERO;
        for b in 1..half_bins {
            self.fft_buf[fft_size - b] = self.fft_buf[b].conj();
        }

        fft(plan, &mut self.fft_buf, true);

        let ifft_scale = 2.0 / (fft_size as f32);
        let gain_start = gains[0];
        let gain_step = (gains[1] - gains[0]) / (block as f32);
        for i in 0..block {
            let gain = gain_start + gain_step * (i as f32);
            output[i] = self.fft_buf[block + i].re * ifft_scale * gain;
        }
    }
}

// Keep DelusionFix's 512-sample implementation, and use the source port's
// real FFT and AVX2/FMA partition accumulation for 1024-sample streams.
enum DspConvolution {
    Small(ConvolutionState),
    Large(convolution::ConvolutionState),
}

impl DspConvolution {
    fn from_desc(desc: &StreamDesc) -> Option<Self> {
        match desc.frames as usize {
            BLOCK_512 => ConvolutionState::from_desc(desc).map(Self::Small),
            BLOCK_SIZE => convolution::ConvolutionState::from_desc(desc).map(Self::Large),
            _ => None,
        }
    }

    fn block(&self) -> usize {
        match self {
            Self::Small(_) => BLOCK_512,
            Self::Large(_) => BLOCK_SIZE,
        }
    }

    fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        match self {
            Self::Small(conv) => conv.process(input, output, gains),
            Self::Large(conv) => conv.process(input, output, gains),
        }
    }
}

struct DspPool {
    sched: Mutex<DspSched>,
    cv: Condvar,
}

struct DspSched {
    ready: VecDeque<Arc<StreamInner>>,
    idle_workers: usize,
    shutdown: bool,
}

impl DspPool {
    fn new(worker_count: usize) -> (Arc<Self>, Vec<JoinHandle<()>>) {
        let pool = Arc::new(Self {
            sched: Mutex::new(DspSched {
                ready: VecDeque::new(),
                idle_workers: 0,
                shutdown: false,
            }),
            cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(worker_count);
        for i in 0..worker_count {
            let p = Arc::clone(&pool);
            match std::thread::Builder::new()
                .name(format!("larp DSP {i}"))
                .spawn(move || dsp_worker(p))
            {
                Ok(h) => workers.push(h),
                Err(e) => {
                    tracing::warn!(%e, worker = i, "failed to spawn DSP worker thread");
                }
            }
        }
        (pool, workers)
    }

    fn enqueue(&self, stream: Arc<StreamInner>) {
        let mut sched = self.sched.lock().unwrap_or_else(|e| e.into_inner());
        sched.ready.push_back(stream);
        if sched.idle_workers > 0 {
            self.cv.notify_one();
        }
    }
}

fn dsp_worker(pool: Arc<DspPool>) {
    super::placement::console_float_mode();
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
        };
        // SAFETY: raising this worker's own priority above normal (below the
        // title's time-critical mixer) so reverb blocks complete well within
        // the 21.3 ms 1-block pipeline budget.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
    }
    loop {
        let stream = {
            let mut sched = pool.sched.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(s) = sched.ready.pop_front() {
                    break s;
                }
                if sched.shutdown {
                    return;
                }
                sched.idle_workers += 1;
                sched = pool.cv.wait(sched).unwrap_or_else(|e| e.into_inner());
                sched.idle_workers -= 1;
            }
        };

        let job = {
            let mut st = stream.state.lock().unwrap_or_else(|e| e.into_inner());
            match st.pending.pop_front() {
                Some(job) => job,
                None => {
                    st.running = false;
                    stream.idle_cv.notify_all();
                    continue;
                }
            }
        };

        if job.output != 0 {
            if let Some(input) = job.input.as_deref() {
                let mut conv_guard = stream.convolution.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(conv) = conv_guard.as_mut() {
                    // SAFETY: `job.output` is the title's output buffer for this
                    // mono convolution block, valid until completion.
                    let output = unsafe {
                        std::slice::from_raw_parts_mut(job.output as *mut f32, input.len())
                    };
                    conv.process(input, output, job.gains);
                }
            } else if job.silence_samples > 0 {
                // SAFETY: the title's output buffer holds `silence_samples` f32s.
                unsafe {
                    std::ptr::write_bytes(job.output as *mut f32, 0, job.silence_samples);
                }
            }
        }

        let requeue = {
            let mut st = stream.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(input) = job.input {
                st.free_inputs.push(input);
            }
            // Recycle the input before publishing completion so the next block
            // can reuse it as soon as the title observes the completed ticket.
            stream.status.result.store(S_OK, Ordering::Relaxed);
            stream.status.completed.store(job.ticket, Ordering::Release);
            if st.pending.is_empty() {
                st.running = false;
                stream.idle_cv.notify_all();
                false
            } else {
                true
            }
        };
        if requeue {
            pool.enqueue(stream);
        }
    }
}

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
    pool: Arc<DspPool>,
    workers: Vec<JoinHandle<()>>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: AtomicU32,
    completed: AtomicU32,
    reserved: AtomicU32,
    result: AtomicI32,
}

const _: () = assert!(size_of::<Status>() == 16);

struct DspJob {
    ticket: u32,
    gains: [f32; 2],
    // Owned input, recycled after completion; size matches the stream's block.
    input: Option<Box<[f32]>>,
    output: usize,
    silence_samples: usize,
}

struct StreamQueueState {
    pending: VecDeque<DspJob>,
    free_inputs: Vec<Box<[f32]>>,
    running: bool,
}

struct StreamInner {
    status: Box<Status>,
    convolution: Mutex<Option<DspConvolution>>,
    state: Mutex<StreamQueueState>,
    idle_cv: Condvar,
}

pub struct Stream {
    dsp: *mut Dsp,
    pool: Arc<DspPool>,
    frames: u32,
    channels: u32,
    has_convolution: bool,
    has_workers: bool,
    inner: Arc<StreamInner>,
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::debug!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP: connected"
    );
    let (pool, workers) = DspPool::new((max_streams as usize).clamp(1, 2));
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
        pool,
        workers,
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    let dsp = unsafe { Box::from_raw(dsp) };
    {
        let mut sched = dsp.pool.sched.lock().unwrap_or_else(|e| e.into_inner());
        sched.shutdown = true;
    }
    dsp.pool.cv.notify_all();
    for worker in dsp.workers {
        let _ = worker.join();
    }
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

fn convolution_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = ["LARP_DSP_CONVOLUTION", "LARP_AUDIO_REVERB"].into_iter()
            .all(|name| std::env::var(name).map_or(true, |value| value.trim() != "0"));
        if !on {
            tracing::info!("audio DSP: convolution reverb disabled");
        }
        on
    })
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    tracing::trace!(
        kind,
        options,
        frames,
        channels,
        "audio DSP stream: activated"
    );
    let (pool, has_workers) = {
        // SAFETY: a connection from XDspConnectWithMaximumStreamLimit.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
        (Arc::clone(&dsp.pool), !dsp.workers.is_empty())
    };
    let convolution = if kind == CONVOLUTION && convolution_enabled() {
        DspConvolution::from_desc(desc)
    } else {
        None
    };
    let has_convolution = convolution.is_some();
    let inner = Arc::new(StreamInner {
        status: Box::new(Status {
            submitted: AtomicU32::new(0),
            completed: AtomicU32::new(0),
            reserved: AtomicU32::new(0),
            result: AtomicI32::new(S_OK),
        }),
        convolution: Mutex::new(convolution),
        state: Mutex::new(StreamQueueState {
            pending: VecDeque::new(),
            free_inputs: Vec::new(),
            running: false,
        }),
        idle_cv: Condvar::new(),
    });
    let new = Box::new(Stream {
        dsp,
        pool,
        frames,
        channels,
        has_convolution,
        has_workers,
        inner,
    });
    // SAFETY: checked non-null; the boxed Status remains valid until deactivation.
    unsafe {
        status.write(&*new.inner.status);
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    {
        let mut state = stream.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.running {
            state = stream.inner.idle_cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Submit one block. Convolution is asynchronous when workers are available.
/// A single stream lock serializes ticket assignment and queue publication.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a live stream and a title-provided command.
    let (stream, command) = unsafe { (&*stream, &*command) };
    let status = &stream.inner.status;
    let mut state = stream.inner.state.lock().unwrap_or_else(|e| e.into_inner());
    let next = status.submitted.load(Ordering::Relaxed).wrapping_add(1);
    status.submitted.store(next, Ordering::Release);
    let convolution = stream.has_convolution && !command.input.is_null() && !command.output.is_null();
    let samples = (stream.frames * stream.channels) as usize;
    let mut schedule = false;
    if stream.has_workers && (convolution || state.running) {
        let input = if convolution {
            let mut copy = state.free_inputs.pop()
                .unwrap_or_else(|| vec![0.0; stream.frames as usize].into_boxed_slice());
            // SAFETY: supported mono convolution, the title supplies one full input block.
            copy.copy_from_slice(unsafe { std::slice::from_raw_parts(command.input, stream.frames as usize) });
            Some(copy)
        } else {
            None
        };
        state.pending.push_back(DspJob {
            ticket: next,
            gains: command.gains,
            input,
            output: command.output as usize,
            silence_samples: if convolution { 0 } else { samples },
        });
        if !state.running {
            state.running = true;
            schedule = true;
        }
    } else {
        if !command.output.is_null() {
            if convolution {
                let mut conv = stream.inner.convolution.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(conv) = conv.as_mut() {
                    // SAFETY: mono convolution with a validated block size.
                    let (input, output) = unsafe {
                        (std::slice::from_raw_parts(command.input, conv.block()),
                         std::slice::from_raw_parts_mut(command.output, conv.block()))
                    };
                    conv.process(input, output, command.gains);
                }
            } else {
                // SAFETY: title provides the output buffer for this stream.
                unsafe { std::ptr::write_bytes(command.output, 0, samples) };
            }
        }
        status.result.store(S_OK, Ordering::Relaxed);
        status.completed.store(next, Ordering::Release);
    }
    drop(state);
    if schedule {
        stream.pool.enqueue(Arc::clone(&stream.inner));
    }
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
pub(super) fn test_desc(kind: u32, frames: u32, channels: u32, ir: &[f32]) -> StreamDesc {
    StreamDesc {
        kind,
        options: 0,
        frames,
        channels,
        ir_floats: ir.len() as u32,
        ir: if ir.is_empty() { std::ptr::null() } else { ir.as_ptr() },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_stream_submissions_publish_unique_tickets() {
        let mut base = vec![0u8; 0x10000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(XDspConnectWithMaximumStreamLimit(base.as_mut_ptr().cast(), base.len() as u32, 1, 2, 2, &mut dsp), S_OK);
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &make_desc(CONVOLUTION, 512, 1, &[]), &mut status, &mut stream), S_OK);
        let address = stream as usize;
        let mut tickets = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..4).map(|_| scope.spawn(move || {
                let command = Command { gains: [1.0; 2], input: std::ptr::null(), output: std::ptr::null_mut(), reserved: 0 };
                (0..50).map(|_| {
                    let mut ticket = 0;
                    assert_eq!(XDspSubmitCommand(address as *mut Stream, &command, &mut ticket), S_OK);
                    ticket
                }).collect::<Vec<_>>()
            })).collect();
            workers.into_iter().flat_map(|w| w.join().unwrap()).collect::<Vec<_>>()
        });
        tickets.sort_unstable();
        assert_eq!(tickets, (1..=200).collect::<Vec<_>>());
        // SAFETY: the stream still owns this status and all submissions joined.
        assert_eq!(unsafe { &*status }.completed.load(Ordering::Acquire), 200);
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    fn make_desc(kind: u32, frames: u32, channels: u32, ir: &[f32]) -> StreamDesc {
        StreamDesc {
            kind,
            options: 0,
            frames,
            channels,
            ir_floats: ir.len() as u32,
            ir: if ir.is_empty() {
                std::ptr::null()
            } else {
                ir.as_ptr()
            },
        }
    }

    #[test]
    fn convolution_bin_scale_and_gain_ramp() {
        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("mono 1024 convolution");

        let mut input = vec![0.0f32; BLOCK_SIZE];
        input[0] = 1.0;
        let mut output = vec![0.0f32; BLOCK_SIZE];

        conv.process(&input, &mut output, [0.25, 0.75]);

        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let gain = 0.25 + 0.5 * (i as f32 / BLOCK_SIZE as f32);
            let expected =
                2.0 * (2.0 * std::f32::consts::PI * 4.0 * n / FFT_SIZE as f32).cos()
                    * IFFT_SCALE
                    * gain;
            assert!(
                (sample - expected).abs() < 1e-5,
                "sample {i}: got {sample}, expected {expected}"
            );
        }
    }

    #[test]
    fn ir_sentinel_skips_final_partition() {
        let mut ir = vec![0.0f32; 2 * FFT_SIZE];
        ir[FFT_SIZE] = f32::from_bits(IR_SENTINEL);
        ir[FFT_SIZE + 2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("1 valid partition remains");
        assert_eq!(conv.num_partitions, 1);

        let mut impulse = vec![0.0f32; BLOCK_SIZE];
        impulse[0] = 1.0;
        let zeros = vec![0.0f32; BLOCK_SIZE];
        let mut output = vec![1.0f32; BLOCK_SIZE];

        conv.process(&impulse, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        let mut only_sentinel = vec![0.0f32; FFT_SIZE];
        only_sentinel[0] = f32::from_bits(IR_SENTINEL);
        let empty_desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &only_sentinel);
        assert!(ConvolutionState::from_desc(&empty_desc).is_none());
    }

    #[test]
    fn spectrum_ring_delays_by_partition() {
        let mut ir = vec![0.0f32; 2 * FFT_SIZE];
        ir[FFT_SIZE + 2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("2-partition convolution");

        let mut impulse = vec![0.0f32; BLOCK_SIZE];
        impulse[0] = 1.0;
        let zeros = vec![0.0f32; BLOCK_SIZE];
        let mut output = vec![0.0f32; BLOCK_SIZE];

        conv.process(&impulse, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let expected =
                2.0 * (2.0 * std::f32::consts::PI * 4.0 * n / FFT_SIZE as f32).cos() * IFFT_SCALE;
            assert!(
                (sample - expected).abs() < 1e-5,
                "delayed sample {i}: got {sample}, expected {expected}"
            );
        }

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));
    }

    #[test]
    fn unsupported_modes_output_silence_and_publish_completion() {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        let hr = XDspConnectWithMaximumStreamLimit(
            dsp_mem.as_mut_ptr().cast(),
            dsp_mem.len() as u32,
            1,
            4,
            2,
            &mut dsp,
        );
        assert_eq!(hr, S_OK);
        assert!(!dsp.is_null());

        for (kind, channels) in [(CONVOLUTION, 2), (2, 1)] {
            let desc = make_desc(kind, BLOCK_SIZE as u32, channels, &[]);
            let mut status_ptr = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(
                XDspActivate(dsp, &desc, &mut status_ptr, &mut stream),
                S_OK
            );
            assert!(!status_ptr.is_null());
            assert!(!stream.is_null());

            let samples = BLOCK_SIZE * channels as usize;
            let input = vec![1.0f32; samples];
            let mut output = vec![1.0f32; samples];
            let cmd = Command {
                gains: [1.0, 1.0],
                input: input.as_ptr(),
                output: output.as_mut_ptr(),
                reserved: 0,
            };
            let mut ticket = 0u32;
            assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
            assert_eq!(ticket, 1);
            assert!(output.iter().all(|&s| s == 0.0));

            // SAFETY: `status_ptr` points to the stream's live status block until deactivation.
            let status = unsafe { &*status_ptr };
            assert_eq!(status.submitted.load(Ordering::Relaxed), 1);
            assert_eq!(status.completed.load(Ordering::Acquire), 1);
            assert_eq!(status.result.load(Ordering::Relaxed), S_OK);

            assert_eq!(XDspDeactivate(stream), S_OK);
        }

        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn asynchronous_convolution_matches_sync_at_both_block_sizes() {
        let mut base = vec![0u8; 0x10000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(XDspConnectWithMaximumStreamLimit(base.as_mut_ptr().cast(), base.len() as u32, 1, 2, 2, &mut dsp), S_OK);
        for block in [BLOCK_512, BLOCK_SIZE] {
            let mut ir = vec![0.0f32; block * 2];
            ir[8] = 1.0;
            let desc = make_desc(CONVOLUTION, block as u32, 1, &ir);
            let mut reference = ConvolutionState::from_desc(&desc).unwrap();
            let mut status = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
            let mut input = vec![0.0f32; block];
            input[0] = 1.0;
            let mut output = vec![0.0f32; block];
            let mut expected = vec![0.0f32; block];
            let gains = [0.25, 0.75];
            reference.process(&input, &mut expected, gains);
            let cmd = Command { gains, input: input.as_ptr(), output: output.as_mut_ptr(), reserved: 0 };
            let mut ticket = 0;
            assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
            assert_eq!(ticket, 1);
            // Wait through the same lifecycle synchronization used by deactivation.
            assert_eq!(XDspDeactivate(stream), S_OK);
            for (actual, wanted) in output.iter().zip(expected.iter()) {
                assert!((actual - wanted).abs() < 1e-6);
            }
        }
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn convolution_supports_512_block() {
        let mut ir = vec![0.0f32; 1024];
        for b in 0..BLOCK_512 {
            ir[2 * b] = if b % 2 == 0 { 0.5 } else { -0.5 };
        }
        let desc = make_desc(CONVOLUTION, BLOCK_512 as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("512-frame convolution supported");
        let mut input = vec![0.0f32; BLOCK_512];
        input[0] = 1.0;
        let mut output = vec![0.0f32; BLOCK_512];
        conv.process(&input, &mut output, [1.0, 1.0]);
        assert!((output[0] - 1.0).abs() < 2e-3, "unexpected 512-block output[0]={}", output[0]);
    }
}
