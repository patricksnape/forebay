use forebay_codec::image::resample::Filter;
use forebay_codec::image::{CropPlan, Decoder, Header, Rect};

/// A bilinear resize of `crop` to `out` (w, h).
fn plan(hd: Header, crop: Rect, out: (u32, u32), scale: bool) -> CropPlan {
    CropPlan::for_output(hd, crop, (crop.w, crop.h), out, scale, Filter::Bilinear)
}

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
        .decode_crop(&j, &plan(hd, crop, (224, 224), false), &mut buf)
        .unwrap();
    assert!(
        c.crop.x >= 0.0 && c.crop.x + c.crop.w <= c.width as f64 + 1e-9,
        "{c:?}"
    );
    let hd = dec.header(&j).unwrap();
    let s = dec
        .decode_crop(&j, &plan(hd, crop, (100, 100), true), &mut buf)
        .unwrap();
    assert!(s.eighths < 8, "{s:?}");
}

#[test]
fn jpeg_size_matches_header() {
    let Some(j) = sample() else { return };
    let hd = Decoder::new().unwrap().header(&j).unwrap();
    assert_eq!(
        forebay_codec::image::jpeg_size(&j).unwrap(),
        (hd.width, hd.height)
    );
    assert_eq!(
        forebay_codec::image::image_size(&j, forebay_codec::image::Format::Auto).unwrap(),
        (640, 480)
    );
    assert!(forebay_codec::image::jpeg_size(b"not a jpeg").is_err());
}

/// `j` cut at `at` and filled up to its length with bytes no marker can start in (0, 1, ..., 255 repeated: every
/// 0xFF is followed by 0x00, a stuffed byte).
fn cut(j: &[u8], at: usize) -> Vec<u8> {
    let mut v = j[..at].to_vec();
    v.extend((0..j.len() - at).map(|i| i as u8));
    v
}

/// Offset of the first DHT marker of a JPEG (its segments walked from SOI).
fn first_dht(j: &[u8]) -> usize {
    let mut i = 2;
    while j[i + 1] != 0xC4 {
        i += 2 + u16::from_be_bytes([j[i + 2], j[i + 3]]) as usize;
    }
    i
}

#[test]
fn a_header_cut_inside_a_huffman_table_does_not_fail_the_images_after_it() {
    let Some(j) = sample() else { return };
    let mut dec = Decoder::new().unwrap();
    let mut buf = vec![];
    assert_eq!(dec.header(&j).unwrap().width, 640);
    // (the table's counts end in garbage: libjpeg fails inside the table)
    let bad = cut(&j, first_dht(&j) + 4 + 1 + 3);
    assert!(dec.header(&bad).is_err());
    assert!(dec.decode_full(&bad, &mut buf).is_err());
    let hd = dec.header(&j).unwrap();
    assert_eq!((hd.width, hd.height), (640, 480));
    let f = dec.decode_full(&j, &mut buf).unwrap();
    assert_eq!((f.width, f.height), (640, 480));
}

#[test]
fn a_header_with_no_scan_does_not_lend_an_older_size_to_the_next_image() {
    let Some(j) = sample() else { return };
    let small =
        forebay_codec::image::transcode::encode_jpeg(&vec![90u8; 64 * 48 * 3], 64, 48, 90).unwrap();
    let mut dec = Decoder::new().unwrap();
    let mut buf = vec![];
    assert_eq!(dec.header(&small).unwrap().width, 64);
    // (the first table's values end in garbage, then no marker before the end: a frame with no scan)
    let bad = cut(&j, first_dht(&j) + 4 + 17 + 2);
    assert!(dec.header(&bad).is_err());
    let hd = dec.header(&j).unwrap();
    assert_eq!((hd.width, hd.height), (640, 480));
    let crop = Rect {
        x: 0.0,
        y: 100.0,
        w: 640.0,
        h: 380.0,
    };
    let c = dec
        .decode_crop(&j, &plan(hd, crop, (224, 224), true), &mut buf)
        .unwrap();
    assert!(c.width > 0 && c.height > 0, "{c:?}");
}

#[test]
fn cmyk_decodes_to_rgb() {
    let j = include_bytes!("data/cmyk_32x16.jpg");
    let mut dec = Decoder::new().unwrap();
    let mut buf = vec![];
    let d = dec.decode_full(j, &mut buf).unwrap();
    assert_eq!((d.width, d.height), (32, 16));
    // The middles of its four squares: cyan, magenta, yellow and half black.
    for (x, y, want) in [
        (4, 4, [0, 255, 255]),
        (28, 4, [255, 0, 255]),
        (4, 12, [255, 255, 0]),
        (28, 12, [127, 127, 127]),
    ] {
        let at = (y * 32 + x) * 3;
        let got = &buf[at..at + 3];
        assert!(
            got.iter()
                .zip(want)
                .all(|(&g, w)| (i32::from(g) - w).abs() <= 3),
            "({x}, {y}): {got:?}, not {want:?}"
        );
    }
    // A failed image before it, and an RGB one after it, change nothing.
    assert!(dec.decode_full(&j[..200], &mut buf).is_err());
    let rgb = sample().unwrap();
    assert_eq!(dec.decode_full(&rgb, &mut buf).unwrap().width, 640);
}

#[test]
fn a_crop_keeps_the_pixels_its_filter_weighs() {
    let j = sample().unwrap();
    let hd = Decoder::new().unwrap().header(&j).unwrap();
    let crop = Rect {
        x: 100.0,
        y: 100.0,
        w: 200.0,
        h: 200.0,
    };
    // (rows: columns also round out to whole iMCUs)
    let rows = |filter, size| {
        let p = CropPlan::for_output(hd, crop, size, (50, 50), false, filter);
        (100 - p.y, p.y + p.height as i32 - 300)
    };
    let own = (crop.w, crop.h);
    assert_eq!(rows(Filter::Nearest, own), (0, 0));
    assert_eq!(rows(Filter::Area, own), (0, 0));
    assert_eq!(rows(Filter::Bilinear, own), (3, 3));
    assert_eq!(rows(Filter::Bicubic, own), (7, 7));
    // The part inside the image of a box twice as large: the filter is as wide as the box's downscale.
    assert_eq!(rows(Filter::Bilinear, (400.0, 400.0)), (5, 5));
}

#[test]
fn a_grey_crop_is_the_luma_of_the_whole_image() {
    let mut dec = Decoder::new().unwrap();
    let (mut whole, mut part) = (vec![], vec![]);
    for j in [
        sample().unwrap(),
        include_bytes!("data/cmyk_32x16.jpg").to_vec(),
    ] {
        let hd = dec.header(&j).unwrap();
        let (w, h) = (hd.width as usize, hd.height as usize);
        dec.decode_full_grey(&j, &mut whole).unwrap();
        assert_eq!(whole.len(), w * h);
        let crop = Rect {
            x: (w / 2) as f64,
            y: (h / 4) as f64,
            w: (w / 3) as f64,
            h: (h / 2) as f64,
        };
        dec.header(&j).unwrap();
        let p = plan(hd, crop, (8, 8), false).grey();
        dec.decode_crop(&j, &p, &mut part).unwrap();
        let pw = p.width as usize;
        assert_eq!(part.len(), pw * p.height as usize);
        for (y, row) in part.chunks_exact(pw).enumerate() {
            let at = (p.y as usize + y) * w + p.x as usize;
            assert_eq!(row, &whole[at..at + pw], "row {y}");
        }
        // Scaled: an eighth or more of the size, one byte per pixel.
        dec.header(&j).unwrap();
        let p = plan(hd, crop, (2, 2), true).grey();
        let d = dec.decode_crop(&j, &p, &mut part).unwrap();
        assert!(d.eighths < 8 && part.len() == (d.width * d.height) as usize);
    }
}
