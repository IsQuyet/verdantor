use super::{TextureError, TexturePixels, byte_length};

pub(crate) fn solid(size: [u16; 2], color: [u8; 4]) -> Result<TexturePixels, TextureError> {
    generate(size, |_, _| color)
}

pub(crate) fn checker(
    size: [u16; 2],
    cell_size: u16,
    colors: [[u8; 4]; 2],
) -> Result<TexturePixels, TextureError> {
    if cell_size == 0 {
        return Err(TextureError::EmptyCell);
    }
    let cell_size = u32::from(cell_size);
    generate(size, |x, y| {
        let odd = (x / cell_size + y / cell_size) % 2 != 0;
        colors[usize::from(odd)]
    })
}

fn generate(
    size: [u16; 2],
    mut pixel: impl FnMut(u32, u32) -> [u8; 4],
) -> Result<TexturePixels, TextureError> {
    let [width, height] = size.map(u32::from);
    let mut rgba = Vec::with_capacity(byte_length(width, height)?);
    for y in 0..height {
        for x in 0..width {
            rgba.extend_from_slice(&pixel(x, y));
        }
    }
    TexturePixels::new(width, height, rgba)
}
