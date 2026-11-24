use forebay_image::{Decoder, Rect};

/// A synthetic 640x480 4:2:0 JPEG (gradients + noise, generated for this test).
fn sample() -> Option<Vec<u8>> {
    Some(include_bytes!("data/synthetic_640x480.jpg").to_vec())
}

#[test]
fn full_crop_scaled_agree_on_size() {
    let Some(j) = sample() else { return };
    let mut dec = Decoder::new().unwrap();
    let mut buf = vec![];
    let hd = dec.header(&j).unwrap();
    let f = dec.decode_full(&j, &mut buf).unwrap();
    assert_eq!((f.width, f.height), (hd.width, hd.height));
    let crop = Rect {
        x: 37.0,
        y: 21.0,
        w: 300.0,
        h: 250.0,
    };
    let hd = dec.header(&j).unwrap();
    let c = dec
        .decode_crop(&j, hd, crop, (224, 224), false, &mut buf)
        .unwrap();
    assert!(
        c.crop.x >= 0.0 && c.crop.x + c.crop.w <= c.width as f64 + 1e-9,
        "{c:?}"
    );
    let hd = dec.header(&j).unwrap();
    let s = dec
        .decode_crop(&j, hd, crop, (100, 100), true, &mut buf)
        .unwrap();
    assert!(s.eighths < 8, "{s:?}");
}

#[test]
fn jpeg_size_matches_header() {
    let Some(j) = sample() else { return };
    let hd = Decoder::new().unwrap().header(&j).unwrap();
    assert_eq!(forebay_image::jpeg_size(&j).unwrap(), (hd.width, hd.height));
    assert_eq!(
        forebay_image::image_size(&j, forebay_image::Format::Auto).unwrap(),
        (640, 480)
    );
    assert!(forebay_image::jpeg_size(b"not a jpeg").is_err());
}
