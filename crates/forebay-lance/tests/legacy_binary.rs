//! Plain binary columns of legacy (0.x) Lance files are indexed in place: each row's manifest range holds
//! exactly its bytes, across fragments, batches, empty values and deleted rows. 2.x files are refused.
use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{BinaryArray, RecordBatch, RecordBatchIterator, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use forebay_lance::{BuildOptions, build};
use forebay_manifest::Manifest;
use lance::dataset::{Dataset, WriteParams};
use lance_file::version::LanceFileVersion;

/// `rows` values of pseudo-random length (0 to 1999 bytes, some empty) and contents, labelled `r{i}`.
fn values(rows: usize) -> (Vec<Vec<u8>>, Vec<String>) {
    let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let blobs = (0..rows)
        .map(|i| {
            let n = if i % 97 == 0 {
                0
            } else {
                (next() % 2000) as usize
            };
            (0..n).map(|_| next() as u8).collect()
        })
        .collect();
    (blobs, (0..rows).map(|i| format!("r{i}")).collect())
}

async fn write(
    uri: &str,
    version: LanceFileVersion,
    blobs: &[Vec<u8>],
    labels: &[String],
) -> Dataset {
    let schema = Arc::new(Schema::new(vec![
        Field::new("image", DataType::Binary, false),
        Field::new("label", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(BinaryArray::from_iter_values(
                blobs.iter().map(|b| b.as_slice()),
            )),
            Arc::new(StringArray::from_iter_values(labels.iter())),
        ],
    )
    .unwrap();
    let params = WriteParams {
        data_storage_version: Some(version),
        max_rows_per_file: 1200,
        max_rows_per_group: 256,
        ..Default::default()
    };
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    Dataset::write(reader, uri, Some(params)).await.unwrap()
}

fn opts(uri: &str) -> BuildOptions<'_> {
    BuildOptions {
        uri,
        version: None,
        blob_columns: vec!["image".into()],
        columns: vec!["label".into()],
        storage_options: HashMap::new(),
        batch_size: 500,
    }
}

#[tokio::test]
async fn legacy_binary_column_is_indexed_in_place() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("legacy.lance");
    let uri = uri.to_str().unwrap();
    let (blobs, labels) = values(3000);
    let mut ds = write(uri, LanceFileVersion::Legacy, &blobs, &labels).await;
    assert_eq!(ds.get_fragments().len(), 3);
    ds.delete("label = 'r5' OR label = 'r1500' OR label = 'r2999'")
        .await
        .unwrap();

    let out = dir.path().join("manifest");
    let stats = build(&opts(uri), &out).await.unwrap();
    assert_eq!(stats.rows, 2997);
    assert_eq!(stats.fallback_rows, 0);

    let m = Manifest::open_with_cache(&out, &dir.path().join("cache")).unwrap();
    let blob = m.blob("image").unwrap();
    let expected: HashMap<&str, &[u8]> = labels
        .iter()
        .map(String::as_str)
        .zip(blobs.iter().map(Vec::as_slice))
        .collect();
    let mut empty = 0;
    for row in 0..m.len() {
        let label = m.value(row, "label").unwrap();
        let label = label
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .value(0)
            .to_string();
        let loc = m.location(row, blob);
        let path = format!("/{}", loc.object.trim_start_matches('/'));
        let bytes = std::fs::read(&path).unwrap();
        let got = &bytes[loc.offset as usize..loc.offset as usize + loc.len as usize];
        assert_eq!(got, expected[label.as_str()], "row {row} ({label})");
        empty += usize::from(loc.len == 0);
    }
    assert!(empty > 0, "the empty values are indexed too");
}

#[tokio::test]
async fn plain_binary_in_a_2x_file_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("v2.lance");
    let uri = uri.to_str().unwrap();
    let (blobs, labels) = values(100);
    write(uri, LanceFileVersion::V2_0, &blobs, &labels).await;
    let err = build(&opts(uri), &dir.path().join("manifest"))
        .await
        .expect_err("refused");
    assert!(
        err.to_string().contains("cannot be read as byte ranges"),
        "{err}"
    );
}
