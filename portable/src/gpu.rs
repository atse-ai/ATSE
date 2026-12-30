//! Thin wgpu layer: adapter choice, buffers, kernel pipelines and step recording.
//!
//! A forward step is recorded as a list of dispatches ([`Step`]); [`Gpu::run`] writes all their parameter blocks into
//! one uniform buffer (each at its own 256-byte-aligned dynamic offset), encodes every dispatch into one compute
//! pass and submits once. Bind groups depend only on the buffers, so they are created once and cached.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::shaders::{self, WFmt};
use crate::shaders_hybrid as hyb;
use crate::{Error, Result};

/// One kernel's parameter block (layout of the WGSL struct `P`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Params {
    pub u: [u32; 12],
    pub f: [f32; 4],
}

const PARAMS_STRIDE: u64 = 256;

/// Writes up to this size go through the queue; larger ones through the staging buffer.
const SMALL_WRITE: u64 = 1 << 20;
/// Size of the persistent upload staging buffer.
const UPLOAD_PIECE: u64 = 16 << 20;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// A storage buffer with a process-unique id (the bind-group cache key).
pub struct Buf {
    pub b: wgpu::Buffer,
    pub id: u64,
    pub size: u64,
}

/// Kernels other than the matrix ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kernel {
    /// `mt`: tokens of the gemv variant (1, 2, 4, 8); 0 for gemm.
    MatMul { f: WFmt, gemm: bool, mt: u32 },
    /// Embedding rows of a weight shard, gathered on the GPU.
    Embed { f: WFmt },
    RmsNorm,
    QkRopeStore,
    /// queries per workgroup (1 or 16)
    AttnScores { qb: u32 },
    AttnSoftmax,
    AttnAv { qb: u32 },
    AttnAvPart,
    AttnAvSum,
    SiluMul,
    Argmax,
    AttnGate,
    ConvSilu,
    L2NormQk,
    GBeta,
    DeltaRule,
    GatedNorm,
    Nll,
}

impl Kernel {
    /// Plain identifier (used as the shader / pipeline label: DXC takes it as a file name).
    pub fn label(self) -> String {
        match self {
            Kernel::MatMul { f, gemm, mt } => {
                if gemm { format!("mm_{}_gemm", f.name()) } else { format!("mm_{}_gemv{mt}", f.name()) }
            }
            Kernel::AttnScores { qb } => format!("attn_scores_q{qb}"),
            Kernel::Embed { f } => format!("embed_{}", f.name()),
            Kernel::AttnAv { qb } => format!("attn_av_q{qb}"),
            other => format!("{other:?}").to_ascii_lowercase(),
        }
    }

    /// (WGSL source, read-only flag of each storage binding 1..).
    fn spec(self) -> (String, Vec<bool>) {
        match self {
            Kernel::MatMul { f, gemm, mt } => {
                let mut ro = vec![true, false];
                ro.extend(std::iter::repeat_n(true, f.extra_buffers()));
                (shaders::matmul(f, gemm, mt), ro)
            }
            Kernel::Embed { f } => {
                let mut ro = vec![true, false];
                ro.extend(std::iter::repeat_n(true, f.extra_buffers()));
                (shaders::embed(f), ro)
            }
            Kernel::RmsNorm => (shaders::with_params(shaders::RMSNORM), vec![true, true, false]),
            Kernel::QkRopeStore => {
                (shaders::with_params(shaders::QK_ROPE_STORE), vec![false, true, true, true, true, false, false])
            }
            Kernel::AttnScores { qb } => (shaders::attn_scores(qb), vec![true, true, true, false]),
            Kernel::AttnSoftmax => (shaders::with_params(shaders::ATTN_SOFTMAX), vec![false, true]),
            Kernel::AttnAv { qb } => (shaders::attn_av(qb), vec![true, true, true, false]),
            Kernel::AttnAvPart => (shaders::with_params(shaders::ATTN_AV_PART), vec![true, true, true, false]),
            Kernel::AttnAvSum => (shaders::with_params(shaders::ATTN_AV_SUM), vec![true, false]),
            Kernel::SiluMul => (shaders::with_params(shaders::SILU_MUL), vec![true, false]),
            Kernel::Argmax => (shaders::with_params(shaders::ARGMAX), vec![true, false]),
            Kernel::Nll => (shaders::with_params(shaders::NLL), vec![true, true, false]),
            Kernel::AttnGate => (shaders::with_params(hyb::ATTN_GATE), vec![true, false]),
            Kernel::ConvSilu => (shaders::with_params(hyb::CONV_SILU), vec![true, true, false, false]),
            Kernel::L2NormQk => (shaders::with_params(hyb::L2NORM_QK), vec![false]),
            Kernel::GBeta => (shaders::with_params(hyb::GBETA), vec![true, true, true, false]),
            Kernel::DeltaRule => (shaders::with_params(hyb::DELTA_RULE), vec![true, true, false, false]),
            Kernel::GatedNorm => (shaders::with_params(hyb::GATED_NORM), vec![false, true, true]),
        }
    }
}

struct Pipe {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

/// One recorded dispatch.
pub struct Dispatch<'a> {
    pub k: Kernel,
    pub bufs: Vec<&'a Buf>,
    pub p: Params,
    pub groups: (u32, u32, u32),
}

/// Dispatches of one submission, in order.
#[derive(Default)]
pub struct Step<'a> {
    pub ops: Vec<Dispatch<'a>>,
}

impl<'a> Step<'a> {
    pub fn push(&mut self, k: Kernel, bufs: Vec<&'a Buf>, p: Params, groups: (u32, u32, u32)) {
        self.ops.push(Dispatch { k, bufs, p, groups });
    }
}

/// Description of an adapter, for listing and selection.
#[derive(Debug, Clone)]
pub struct AdapterDesc {
    pub index: usize,
    pub name: String,
    pub backend: wgpu::Backend,
    pub kind: wgpu::DeviceType,
    pub driver: String,
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    pub limits: wgpu::Limits,
    pipes: RefCell<HashMap<Kernel, Pipe>>,
    groups: RefCell<HashMap<(Kernel, Vec<u64>), wgpu::BindGroup>>,
    params: RefCell<Option<wgpu::Buffer>>,
    staging: RefCell<Option<wgpu::Buffer>>,
    /// Bytes of storage buffers currently allocated through [`Gpu::alloc`] (weights, caches, work buffers).
    pub allocated: RefCell<u64>,
    /// Persistent staging buffer of large uploads ([`Gpu::write`]); mapped while idle.
    upload_buf: RefCell<Option<wgpu::Buffer>>,
}

fn parse_backends(s: Option<&str>) -> Result<wgpu::Backends> {
    Ok(match s.map(str::to_ascii_lowercase).as_deref() {
        None | Some("auto") => wgpu::Backends::PRIMARY,
        Some("vulkan") => wgpu::Backends::VULKAN,
        Some("dx12") => wgpu::Backends::DX12,
        Some("metal") => wgpu::Backends::METAL,
        Some("gl") => wgpu::Backends::GL,
        Some(o) => return Err(Error::msg(format!("unknown backend '{o}' (auto, vulkan, dx12, metal, gl)"))),
    })
}

fn instance() -> wgpu::Instance {
    let mut d = wgpu::InstanceDescriptor::new_without_display_handle();
    // allocations past 95% of the driver's memory budget fail (out of memory) instead of being placed in shared
    // system memory: the engine runs from GPU memory only
    d.memory_budget_thresholds = wgpu::MemoryBudgetThresholds { for_resource_creation: Some(95), for_device_loss: None };
    wgpu::Instance::new(d)
}

/// Adapters of the given backends, discrete GPUs first, software rasterizers last.
fn adapters(backend: Option<&str>) -> Result<Vec<wgpu::Adapter>> {
    let mut v = pollster::block_on(instance().enumerate_adapters(parse_backends(backend)?));
    let rank = |a: &wgpu::Adapter| {
        let i = a.get_info();
        let kind = match i.device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu | wgpu::DeviceType::Other => 2,
            wgpu::DeviceType::Cpu => 3,
        };
        // Vulkan first, then the platform API (DX12 / Metal), GL last
        let be = match i.backend {
            wgpu::Backend::Vulkan => 0,
            wgpu::Backend::Metal | wgpu::Backend::Dx12 => 1,
            _ => 2,
        };
        (kind, be)
    };
    v.sort_by_key(rank);
    // the same GPU can be listed twice by one backend (e.g. two Vulkan ICDs): keep the first
    let mut seen = std::collections::HashSet::new();
    v.retain(|a| {
        let i = a.get_info();
        seen.insert((i.backend, i.name.clone(), i.device, i.driver.clone()))
    });
    Ok(v)
}

pub fn list_adapters(backend: Option<&str>) -> Result<Vec<AdapterDesc>> {
    Ok(adapters(backend)?
        .iter()
        .enumerate()
        .map(|(index, a)| {
            let i = a.get_info();
            AdapterDesc { index, name: i.name, backend: i.backend, kind: i.device_type, driver: i.driver_info }
        })
        .collect())
}

impl Gpu {
    /// Open adapter `index` of [`list_adapters`] (None: the first, i.e. the best ranked).
    pub fn open(backend: Option<&str>, index: Option<usize>) -> Result<Gpu> {
        let list = adapters(backend)?;
        if list.is_empty() {
            return Err(Error::msg("no GPU adapter found (install a Vulkan, DX12 or Metal driver)"));
        }
        let i = index.unwrap_or(0);
        let adapter = list.into_iter().nth(i).ok_or_else(|| Error::msg(format!("no adapter #{i} (see `devices`)")))?;
        let info = adapter.get_info();
        // take everything the adapter offers: buffer sizes and workgroup memory differ widely between vendors
        let limits = adapter.limits();
        // what the kernels use (shaders.rs): prefill matmul 16 KiB tiles + NRA state table (<= 1 KiB) + modifiers,
        // 256-invocation workgroups, 7 storage buffers in the q/k RoPE + KV-store kernel
        let need = [
            ("workgroup memory (bytes)", limits.max_compute_workgroup_storage_size, 18 * 1024),
            ("invocations per workgroup", limits.max_compute_invocations_per_workgroup, 256),
            ("storage buffers per kernel", limits.max_storage_buffers_per_shader_stage, 7),
        ];
        for (what, have, want) in need {
            if have < want {
                return Err(Error::msg(format!("{}: {what} {have} < {want} needed by atse-anygpu", info.name)));
            }
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("atse-anygpu"),
            required_features: wgpu::Features::empty(),
            required_limits: limits.clone(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| Error::msg(format!("request_device: {e}")))?;
        Ok(Gpu {
            device,
            queue,
            info,
            limits,
            pipes: RefCell::new(HashMap::new()),
            groups: RefCell::new(HashMap::new()),
            params: RefCell::new(None),
            staging: RefCell::new(None),
            allocated: RefCell::new(0),
            upload_buf: RefCell::new(None),
        })
    }

    /// Largest single storage binding (bytes).
    pub fn max_binding(&self) -> u64 {
        self.limits.max_storage_buffer_binding_size.min(self.limits.max_buffer_size)
    }

    pub fn alloc(&self, bytes: u64, label: &str) -> Result<Buf> {
        let size = bytes.max(4).div_ceil(4) * 4;
        if size > self.max_binding() {
            return Err(Error::msg(format!(
                "{label}: buffer of {size} bytes exceeds this GPU's largest storage binding ({} bytes)",
                self.max_binding()
            )));
        }
        // GPU memory only: past the instance's memory budget (see `instance`) creation fails instead of spilling to
        // system RAM, and the error comes back here instead of aborting the process
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(Error::msg(format!(
                "not enough GPU memory: {label} needs {:.0} MiB with {:.0} MiB already in use by this model ({e}); \
                 use a smaller model / format or a shorter --ctx (atse-anygpu does not spill to system RAM)",
                size as f64 / 1048576.0,
                *self.allocated.borrow() as f64 / 1048576.0
            )));
        }
        *self.allocated.borrow_mut() += size;
        Ok(Buf { b, id: NEXT_ID.fetch_add(1, Ordering::Relaxed), size })
    }

    pub fn upload(&self, data: &[u8], label: &str) -> Result<Buf> {
        let b = self.alloc(data.len() as u64, label)?;
        self.write(&b, 0, data);
        Ok(b)
    }

    pub fn upload_f32(&self, v: &[f32], label: &str) -> Result<Buf> {
        self.upload(bytemuck::cast_slice(v), label)
    }

    pub fn upload_u32(&self, v: &[u32], label: &str) -> Result<Buf> {
        self.upload(bytemuck::cast_slice(v), label)
    }

    /// Write `data` at `offset` of `b` (ordered before the next submission's work). Pads to a multiple of 4 bytes.
    /// Small writes go through the queue; large ones (weights) through one reused staging buffer of
    /// [`UPLOAD_PIECE`], so staging memory stays fixed whatever the model size.
    pub fn write(&self, b: &Buf, offset: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if data.len() as u64 > SMALL_WRITE {
            for (i, piece) in data.chunks(UPLOAD_PIECE as usize).enumerate() {
                self.upload_piece(b, offset + i as u64 * UPLOAD_PIECE, piece);
            }
            return;
        }
        if data.len().is_multiple_of(4) {
            self.queue.write_buffer(&b.b, offset, data);
        } else {
            let mut v = data.to_vec();
            v.resize(data.len().div_ceil(4) * 4, 0);
            self.queue.write_buffer(&b.b, offset, &v);
        }
    }

    /// Copy one piece (<= UPLOAD_PIECE bytes) through the persistent staging buffer and wait for the copy.
    fn upload_piece(&self, b: &Buf, offset: u64, piece: &[u8]) {
        let len = (piece.len() as u64).div_ceil(4) * 4;
        let mut up = self.upload_buf.borrow_mut();
        let st = up.get_or_insert_with(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("upload staging"),
                size: UPLOAD_PIECE,
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            })
        });
        {
            let mut view = st.get_mapped_range_mut(0..len).expect("staging buffer is mapped");
            if piece.len() as u64 == len {
                view.copy_from_slice(piece);
            } else {
                let mut v = piece.to_vec();
                v.resize(len as usize, 0);
                view.copy_from_slice(&v);
            }
        }
        st.unmap();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(st, 0, &b.b, offset, len);
        self.queue.submit([enc.finish()]);
        // map again for the next piece: completes once this copy has run
        st.map_async(wgpu::MapMode::Write, .., |_| {});
        self.wait_blocking();
    }

    fn pipe(&self, k: Kernel) -> Result<()> {
        if self.pipes.borrow().contains_key(&k) {
            return Ok(());
        }
        let (src, ro) = k.spec();
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&k.label()),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let mut entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<Params>() as u64),
            },
            count: None,
        }];
        for (i, &read_only) in ro.iter().enumerate() {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: i as u32 + 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        let layout = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
        let pl = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&k.label()),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        self.pipes.borrow_mut().insert(k, Pipe { pipeline, layout });
        Ok(())
    }

    fn params_buffer(&self, n: usize) -> wgpu::Buffer {
        let need = (n.max(1) as u64) * PARAMS_STRIDE;
        let mut p = self.params.borrow_mut();
        if p.as_ref().is_none_or(|b| b.size() < need) {
            // new buffer: every cached bind group refers to the old one
            self.groups.borrow_mut().clear();
            *p = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("params"),
                size: need.next_power_of_two().max(64 * PARAMS_STRIDE),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        p.as_ref().unwrap().clone()
    }

    /// Encode and submit a step (does not wait).
    pub fn run(&self, step: &Step) -> Result<()> {
        if step.ops.is_empty() {
            return Ok(());
        }
        let pbuf = self.params_buffer(step.ops.len());
        let mut blob = vec![0u8; step.ops.len() * PARAMS_STRIDE as usize];
        for (i, op) in step.ops.iter().enumerate() {
            let o = i * PARAMS_STRIDE as usize;
            blob[o..o + std::mem::size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(&op.p));
        }
        self.queue.write_buffer(&pbuf, 0, &blob);
        for op in &step.ops {
            self.pipe(op.k)?;
        }
        let pipes = self.pipes.borrow();
        // bind groups first (they must outlive the pass)
        {
            let mut groups = self.groups.borrow_mut();
            for op in &step.ops {
                let key = (op.k, op.bufs.iter().map(|b| b.id).collect::<Vec<_>>());
                if groups.contains_key(&key) {
                    continue;
                }
                let pipe = &pipes[&op.k];
                let mut entries = vec![wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &pbuf,
                        offset: 0,
                        size: std::num::NonZeroU64::new(std::mem::size_of::<Params>() as u64),
                    }),
                }];
                for (i, b) in op.bufs.iter().enumerate() {
                    entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: b.b.as_entire_binding() });
                }
                let g = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.layout, entries: &entries });
                groups.insert(key, g);
            }
        }
        let groups = self.groups.borrow();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            for (i, op) in step.ops.iter().enumerate() {
                let key = (op.k, op.bufs.iter().map(|b| b.id).collect::<Vec<_>>());
                pass.set_pipeline(&pipes[&op.k].pipeline);
                pass.set_bind_group(0, &groups[&key], &[(i as u64 * PARAMS_STRIDE) as u32]);
                let (x, y, z) = op.groups;
                if x > 0 && y > 0 && z > 0 {
                    pass.dispatch_workgroups(x, y, z);
                }
            }
        }
        self.queue.submit([enc.finish()]);
        Ok(())
    }

    /// Zero a buffer (ordered after earlier submissions, before later ones).
    pub fn clear(&self, b: &Buf) {
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.clear_buffer(&b.b, 0, None);
        self.queue.submit([enc.finish()]);
    }

    /// Copy the whole of `src` to `dst` (same size; ordered with the other submissions).
    pub fn copy_all(&self, pairs: &[(&Buf, &Buf)]) {
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        for (src, dst) in pairs {
            enc.copy_buffer_to_buffer(&src.b, 0, &dst.b, 0, src.size);
        }
        self.queue.submit([enc.finish()]);
    }

    /// Wait for all submitted work. A blocking wait: measured 12-02 on the 8B decode loop, it costs ~10% of one CPU
    /// core (command recording and submission included); sleeping between checks saved 2 points but lost 3% speed.
    pub fn wait(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| Error::msg(format!("GPU wait: {e}")))
    }

    /// Blocking wait for short copies while loading.
    fn wait_blocking(&self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Read `bytes` bytes at `offset` of `b` (waits for all submitted work).
    pub fn download(&self, b: &Buf, offset: u64, bytes: u64) -> Result<Vec<u8>> {
        let size = bytes.div_ceil(4) * 4;
        let mut st = self.staging.borrow_mut();
        if st.as_ref().is_none_or(|s| s.size() < size) {
            *st = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging"),
                size: size.next_power_of_two(),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let staging = st.as_ref().unwrap();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(&b.b, offset, staging, 0, size);
        self.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, 0..size, move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv()
            .map_err(|_| Error::msg("map callback dropped"))?
            .map_err(|e| Error::msg(format!("map: {e}")))?;
        let out = {
            let view = staging.get_mapped_range(0..size).map_err(|e| Error::msg(format!("map range: {e:?}")))?;
            view[..bytes as usize].to_vec()
        };
        staging.unmap();
        Ok(out)
    }

    pub fn download_f32(&self, b: &Buf, offset_elems: u64, n: usize) -> Result<Vec<f32>> {
        let raw = self.download(b, offset_elems * 4, n as u64 * 4)?;
        Ok(bytemuck::pod_collect_to_vec(&raw))
    }

    pub fn download_u32(&self, b: &Buf, offset_elems: u64, n: usize) -> Result<Vec<u32>> {
        let raw = self.download(b, offset_elems * 4, n as u64 * 4)?;
        Ok(bytemuck::pod_collect_to_vec(&raw))
    }
}

/// Workgroup grid for `n` linear groups when one dimension allows at most 65535.
pub fn grid(n: u32) -> (u32, u32) {
    if n <= 65535 { (n.max(1), 1) } else { (65535, n.div_ceil(65535)) }
}

/// Release this process's resident pages (Windows): pages of the memory-mapped model file that were copied to the
/// GPU stay in the OS file cache (standby) instead of counting as this process's RAM. No-op elsewhere.
pub fn trim_working_set() {
    #[cfg(windows)]
    {
        extern "system" {
            fn GetCurrentProcess() -> isize;
            fn K32EmptyWorkingSet(process: isize) -> i32;
        }
        // SAFETY: plain Win32 calls on the current-process pseudo handle; no memory is passed.
        unsafe {
            K32EmptyWorkingSet(GetCurrentProcess());
        }
    }
}
