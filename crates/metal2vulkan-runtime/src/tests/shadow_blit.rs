use super::blit_holds::{over_host, shadow_device, Host, Scratch, WAIT};
use super::merge_scratch::{read, staged};
use crate::{
    BlitOption, ClearColor, IoSurfacePlane, LoadAction, Origin, RenderPassDescriptor, Size,
    StoreAction, TextureDescriptor,
};
use metal2vulkan::metal::{PixelFormat, TextureUsage};
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;

#[test]
fn a_pitched_blit_reads_the_carried_image_only_until_a_buffer_write() {
    let scratch = Scratch::new("shadow-blit");
    let host = Host::new();
    host.fill(0x53535353);
    let device = shadow_device(&scratch.0);
    assert!(device.settle_submit_checks(WAIT));
    let queue = device.new_command_queue().unwrap();
    let mut source = vec![0x53; 256 + 17 * 224];
    let Some(buffer) = over_host(&device, &host, &Arc::new(AtomicUsize::new(0))) else {
        return;
    };
    let mut desc = TextureDescriptor::texture_2d(PixelFormat::RGBA8Unorm, 37, 17, false);
    desc.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
    desc.resource_options = buffer.resource_options();
    let texture = buffer
        .new_texture_with_iosurface_plane(&desc, IoSurfacePlane::new(256, 224, false))
        .unwrap();
    assert!(texture.shadow().is_some());
    let mut pass = RenderPassDescriptor::new();
    let color = &mut pass.color_attachments[0];
    color.texture = Some(texture.clone());
    color.load_action = LoadAction::Clear;
    color.store_action = StoreAction::Store;
    color.clear_color = ClearColor::new(1.0, 0.0, 1.0, 1.0);
    let mut expected = vec![0x29; 12 + 13 * 144];
    let first = staged(&device, &expected);
    let second = staged(&device, &expected);
    let before = device.work_counts();
    let cmd = queue.command_buffer().unwrap();
    cmd.render_command_encoder(&pass)
        .unwrap()
        .end_encoding()
        .unwrap();
    let mut blit = cmd.blit_command_encoder().unwrap();
    let at = 256 + 2 * 224 + 2 * 4;
    for (out, overwrite) in [(&first, false), (&second, true)] {
        if overwrite {
            blit.fill_buffer(&buffer, at..at + 4, 0x97).unwrap();
        }
        let lookups = device.work_counts().no_copy_lies_read;
        blit.copy_from_texture_to_buffer(
            &texture,
            0,
            0,
            Origin::new(2, 1, 0),
            Size::new(31, 13, 1),
            out,
            12,
            144,
            13 * 144,
            BlitOption::None,
        )
        .unwrap();
        assert!(
            device.work_counts().no_copy_lies_read - lookups < 13,
            "a pitched blit must not lock the host pages for every row"
        );
    }
    blit.end_encoding().unwrap();
    cmd.commit().unwrap();
    cmd.wait_until_completed_for(WAIT).unwrap();
    assert_eq!(cmd.error(), None);
    let after = device.work_counts();
    assert_eq!(after.row_copy_regions - before.row_copy_regions, 13);
    assert_eq!(
        after.commands_recorded.cmd_copy_image_to_buffer
            - before.commands_recorded.cmd_copy_image_to_buffer,
        2
    );
    assert_eq!(
        after.shadow_texels_copied_back - before.shadow_texels_copied_back,
        37 * 17
    );
    for row in source[256..].as_chunks_mut::<224>().0 {
        row[..37 * 4]
            .as_chunks_mut::<4>()
            .0
            .fill([255, 0, 255, 255]);
    }
    for row in expected[12..].as_chunks_mut::<144>().0 {
        row[..31 * 4]
            .as_chunks_mut::<4>()
            .0
            .fill([255, 0, 255, 255]);
    }
    assert_eq!(read(&first, first.length()), expected);
    expected[12 + 144..12 + 144 + 4].fill(0x97);
    source[at as usize..at as usize + 4].fill(0x97);
    assert_eq!(read(&second, second.length()), expected);
    assert_eq!(read(&buffer, source.len() as u64), source);
}
