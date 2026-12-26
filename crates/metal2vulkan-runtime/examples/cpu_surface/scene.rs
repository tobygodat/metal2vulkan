use super::{common, HEIGHT, PITCH, ROW, WIDTH};

pub(super) struct Rect(usize, usize, usize, usize, [u8; 3]);

pub(super) fn scene(tick: usize) -> Vec<Rect> {
    let mint = [119, 249, 202];
    let ink = [19, 20, 34];
    let paper = [245, 238, 209];
    let pad = [51, 50, 72];
    let tracks = [mint, [255, 123, 102], [165, 148, 251], [247, 206, 93]];
    let beat = tick / 4 % 8;
    let mut rects = vec![
        Rect(0, 0, WIDTH, HEIGHT, ink),
        Rect(23, 32, 72, 10, paper),
        Rect(23, 52, 45, 10, paper),
        Rect(381, 32, 9, 30, mint),
        Rect(398, 32, 9, 30, mint),
        Rect(23, 101, 384, 196, [35, 34, 56]),
    ];
    for i in 0..36 {
        let phase = (i + tick) % 36;
        let h = 5 + (phase * 29 + i * 37) % 73;
        rects.push(Rect(38 + i * 10, 199 - h, 5, 2 * h, tracks[i / 9]));
    }
    for (row, color) in tracks.into_iter().enumerate() {
        let y = 344 + row * 121;
        rects.push(Rect(23, y, 12, 10, color));
        rects.push(Rect(44, y, 29 + row * 12, 10, paper));
        for i in 0..8 {
            let active = (i + row * 2 + tick / 32).is_multiple_of(row + 2);
            let x = 23 + i * 49;
            rects.push(Rect(x, y + 27, 41, 60, if active { color } else { pad }));
            if i == beat {
                rects.push(Rect(x, y + 92, 41, 5, paper));
            }
        }
    }
    rects.push(Rect(23, 865, 384, 10, pad));
    rects.push(Rect(23, 865, 1 + tick % 384, 10, mint));
    rects
}

pub(super) fn vertices(rects: &[Rect]) -> (Vec<u8>, Vec<u8>) {
    let mut positions = Vec::new();
    let mut colors = Vec::new();
    for &Rect(x, y, w, h, rgb) in rects {
        for (u, v) in [(0, 0), (w, 0), (0, h), (w, 0), (w, h), (0, h)] {
            positions.extend((2. * (x + u) as f32 / WIDTH as f32 - 1.).to_le_bytes());
            positions.extend((1. - 2. * (y + v) as f32 / HEIGHT as f32).to_le_bytes());
            for c in [rgb[0], rgb[1], rgb[2], 255] {
                colors.extend((c as f32 / 255.).to_le_bytes());
            }
        }
    }
    (positions, colors)
}

pub(super) fn verify(rects: &[Rect], pixels: &[u8], mapped: &[u8]) -> common::Result<()> {
    let mut expected = vec![[0; 4]; WIDTH * HEIGHT];
    for &Rect(x, y, w, h, [r, g, b]) in rects {
        for row in y..y + h {
            expected[row * WIDTH + x..row * WIDTH + x + w].fill([b, g, r, 255]);
        }
    }
    for (name, data, pitch) in [("blit", pixels, ROW), ("shared", mapped, PITCH)] {
        for y in 0..HEIGHT {
            let row = &data[y * pitch..y * pitch + ROW];
            let want = expected[y * WIDTH..(y + 1) * WIDTH].as_flattened();
            if row != want {
                let x = row.iter().zip(want).take_while(|(p, c)| p == c).count() / 4;
                return Err(format!("{name}: wrong pixel at ({x},{y})").into());
            }
            if data[y * pitch + ROW..(y + 1) * pitch]
                .iter()
                .any(|&b| b != 0)
            {
                return Err(format!("modified padding in row {y}").into());
            }
        }
    }
    Ok(())
}

#[test]
fn rejects_stale_pixels_on_either_path_and_writes_to_padding() {
    let mut mapped = vec![0; super::LENGTH];
    let mut pixels = vec![0; ROW * HEIGHT];
    let rect = [Rect(WIDTH - 1, HEIGHT - 1, 1, 1, [1, 2, 3])];
    assert!(verify(&rect, &pixels, &mapped).is_err());
    pixels[ROW * HEIGHT - 4..].copy_from_slice(&[3, 2, 1, 255]);
    assert!(verify(&rect, &pixels, &mapped).is_err());
    let end = (HEIGHT - 1) * PITCH + ROW;
    mapped[end - 4..end].copy_from_slice(&[3, 2, 1, 255]);
    verify(&rect, &pixels, &mapped).unwrap();
    mapped[end] = 1;
    assert!(verify(&rect, &pixels, &mapped).is_err());
}
