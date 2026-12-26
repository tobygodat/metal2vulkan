//! Render a changing step sequencer to a shared BGRA surface on a CPU Vulkan device.
//! Run with `cargo run --release -p metal2vulkan-runtime --example cpu_surface`.
//! `SURFACE_FRAMES` (60), `SURFACE_SEED` (0), `SURFACE_EVERY` (0: final capture only).
//! `SURFACE_OUTPUT` optionally names the final tightly packed 430×932 BGRA file.

#[path = "../common/mod.rs"]
mod common;
mod scene;

use scene::{scene, verify, vertices};

use metal2vulkan::metal::{PixelFormat, PrimitiveType, TextureUsage};
use metal2vulkan::pipeline::{ColorAttachmentDescriptor, RenderPipelineDescriptor, StageSource};
use metal2vulkan_runtime::{
    BlitOption, Buffer, BufferContents, BufferDescriptor, ClearColor, Device, DeviceKind,
    DeviceOptions, HostBacking, HostMemory, HostRam, HostRamUse, IoSurfacePlane, LoadAction,
    Origin, PipelineOptions, RenderPassDescriptor, ResourceOptions, Size, StoreAction,
    TextureDescriptor,
};
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::{Duration, Instant};

const WIDTH: usize = 430;
const HEIGHT: usize = 932;
const ROW: usize = WIDTH * 4;
const PITCH: usize = ROW.next_multiple_of(64);
const LENGTH: usize = (PITCH * HEIGHT).next_multiple_of(65536);
const FORMAT: PixelFormat = PixelFormat::BGRA8Unorm;

#[cfg(unix)]
fn surface(device: &Device) -> common::Result<(HostRamUse, Buffer)> {
    struct Pages(usize);
    impl Drop for Pages {
        fn drop(&mut self) {
            unsafe { libc::munmap(self.0 as *mut _, LENGTH) };
        }
    }
    let address = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            LENGTH,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_ANON | libc::MAP_SHARED,
            -1,
            0,
        )
    };
    if address == libc::MAP_FAILED {
        return Err(std::io::Error::last_os_error().into());
    }
    let pages = Arc::new(Pages(address as usize));
    let start = NonNull::new(address.cast()).ok_or("null mapping")?;
    let ram = unsafe { HostRam::new(&[(start, LENGTH as u64)], Some(Box::new(pages.clone()))) }?;
    let usage = device.use_host_ram(&Arc::new(ram))?;
    let memory = unsafe { HostMemory::new(start) }.with_runs(Arc::new(|at, len| {
        Some(std::iter::once(at..at + len).collect())
    }));
    let buffer = device.new_buffer_with_descriptor(BufferDescriptor::new(
        LENGTH as u64,
        ResourceOptions::shared(),
        BufferContents::NoCopy {
            memory,
            deallocator: None,
            keep_alive: Some(Box::new(pages)),
        },
    ))?;
    assert_eq!(buffer.host_backing(), Some(HostBacking::InHostRam));
    Ok((usage, buffer))
}

#[cfg(not(unix))]
fn surface(_: &Device) -> common::Result<(HostRamUse, Buffer)> {
    Err("shared pages require Unix".into())
}

fn option(name: &str, default: usize) -> common::Result<usize> {
    Ok(std::env::var(name).map_or(Ok(default), |s| s.parse())?)
}

/// The command has completed. No CPU or device writer may access the buffer until verification ends.
unsafe fn completed_bytes(buffer: &Buffer) -> common::Result<&[u8]> {
    let pointer = buffer.contents().ok_or("no mapped bytes")?;
    Ok(unsafe { std::slice::from_raw_parts(pointer.as_ptr(), buffer.length() as usize) })
}

fn main() -> common::Result<()> {
    let frames = option("SURFACE_FRAMES", 60)?;
    let every = option("SURFACE_EVERY", 0)?;
    let seed = option("SURFACE_SEED", 0)?;
    if !(1..=100_000).contains(&frames) || seed > usize::MAX - frames - 36 {
        return Err("invalid frame range".into());
    }
    let mut options = DeviceOptions::default();
    options.kinds = vec![DeviceKind::Cpu];
    let device = Device::system_default_with(&options)?;
    println!("device: {}", device.name());
    let probes = Instant::now();
    if !device.settle_submit_checks(Duration::from_secs(30))
        || !device.settle_in_place_checks(Duration::from_secs(30))
    {
        return Err("device checks did not settle".into());
    }
    let probes = probes.elapsed();
    let library = common::library(&device)?;
    let vertex = library.new_function_with_name("colored_vertex")?;
    let fragment = library.new_function_with_name("colored_fragment")?;
    let mut desc =
        RenderPipelineDescriptor::new(StageSource::Function(vertex.function_descriptor()));
    desc.fragment = Some(StageSource::Function(fragment.function_descriptor()));
    desc.color_attachments[0] = Some(ColorAttachmentDescriptor::new(FORMAT));
    let cold = device.shader_cache_statistics();
    let start = Instant::now();
    let state = device.new_render_pipeline_state(&desc, &PipelineOptions::default())?;
    let pipeline = start.elapsed();
    let cache = device.shader_cache_statistics();
    let initial = device.work_counts();
    let (_usage, buffer) = surface(&device)?;
    let mut texture = TextureDescriptor::texture_2d(FORMAT, WIDTH as u64, HEIGHT as u64, false);
    texture.resource_options = buffer.resource_options();
    texture.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
    let target = buffer
        .new_texture_with_iosurface_plane(&texture, IoSurfacePlane::new(0, PITCH as u64, false))?;
    let mut pass = RenderPassDescriptor::new();
    let attachment = &mut pass.color_attachments[0];
    attachment.texture = Some(target.clone());
    attachment.load_action = LoadAction::Clear;
    attachment.clear_color = ClearColor::new(0., 0., 0., 1.);
    attachment.store_action = StoreAction::Store;
    let readback = device.new_buffer((ROW * HEIGHT) as u64, ResourceOptions::shared())?;
    let queue = device.new_command_queue()?;
    let before = device.work_counts();
    let mut durations = Vec::new();
    let mut checks = 0;
    let mut verify_time = Duration::ZERO;
    for frame in 1..=frames {
        let start = Instant::now();
        let rects = scene(seed + frame);
        let (positions, colors) = vertices(&rects);
        let positions = device.new_buffer_with_bytes(&positions, ResourceOptions::shared())?;
        let colors = device.new_buffer_with_bytes(&colors, ResourceOptions::shared())?;
        let command = queue.command_buffer()?;
        let mut draw = command.render_command_encoder(&pass)?;
        draw.set_render_pipeline_state(&state)?;
        draw.set_vertex_buffer(Some(&positions), 0, 0)?;
        draw.set_vertex_buffer(Some(&colors), 0, 1)?;
        draw.draw_primitives(PrimitiveType::Triangle, 0, (6 * rects.len()) as u32, 1, 0)?;
        draw.end_encoding()?;
        let capture = frame == frames || (every != 0 && frame % every == 0);
        if capture {
            let mut blit = command.blit_command_encoder()?;
            blit.copy_from_texture_to_buffer(
                &target,
                0,
                0,
                Origin::new(0, 0, 0),
                Size::new(WIDTH as u64, HEIGHT as u64, 1),
                &readback,
                0,
                ROW as u64,
                (ROW * HEIGHT) as u64,
                BlitOption::None,
            )?;
            blit.end_encoding()?;
        }
        common::run(&command)?;
        durations.push(start.elapsed());
        if capture {
            let check = Instant::now();
            unsafe {
                verify(
                    &rects,
                    completed_bytes(&readback)?,
                    completed_bytes(&buffer)?,
                )?
            };
            checks += 1;
            verify_time += check.elapsed();
            if frame == frames {
                if let Some(path) = std::env::var_os("SURFACE_OUTPUT") {
                    std::fs::write(path, common::bytes(&readback)?)?;
                }
            }
        }
    }
    let after = device.work_counts();
    let draws = after.commands_recorded.cmd_draw - before.commands_recorded.cmd_draw;
    let submits = after.queue_submissions - before.queue_submissions;
    assert_eq!(draws, frames as u64);
    assert!(submits >= draws);
    let imports = after.host_ram_chunks_imported - initial.host_ram_chunks_imported;
    assert_eq!(imports, 1);
    assert_eq!(after.device_recoveries, 0);
    assert_eq!(after.draws_dropped_unmade, 0);
    let total: Duration = durations.iter().sum();
    let first = durations[0];
    durations.sort();
    println!(
        "frames={frames} checks={checks} draws={draws} submits={submits} imports={imports} \
         in_place={} shadow_copies={} shadow_texels_back={} row_regions={} cache_hits={} cache_misses={} \
         image_reads={} probes_us={} pipeline_us={} first_us={} p50_us={} p95_us={} render_us={} verify_us={}",
        after.host_textures_in_place - initial.host_textures_in_place,
        after.shadow_copies - before.shadow_copies,
        after.shadow_texels_copied_back - before.shadow_texels_copied_back,
        after.row_copy_regions - before.row_copy_regions,
        cache.hits - cold.hits, cache.misses - cold.misses,
        after.commands_recorded.cmd_copy_image_to_buffer - before.commands_recorded.cmd_copy_image_to_buffer,
        probes.as_micros(), pipeline.as_micros(), first.as_micros(), durations[frames/2].as_micros(), durations[frames * 95/100].as_micros(), total.as_micros(), verify_time.as_micros()
    );
    Ok(())
}
