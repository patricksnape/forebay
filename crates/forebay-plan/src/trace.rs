//! Trace of an executed plan (feature `arrow`): one Arrow IPC row per item a rank consumed, with the
//! draws and — once the engine resolved them — the exact times. Input for priming (V1a: rows in plan
//! order, transcoded at the resolved spans) and for audits ("what did step 50 000 see?").
//!
//! Schema metadata records the plan configuration and the planner version, so a trace says how to
//! regenerate itself.
use crate::plan::{Config, Item};
use crate::sampler::{Align, Pick, Resolved};
use arrow::array::{
    ArrayRef, BooleanBuilder, Float64Builder, ListBuilder, UInt8Builder, UInt32Builder,
    UInt64Builder,
};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::error::ArrowError;
use arrow::ipc::writer::FileWriter;
use arrow::record_batch::RecordBatch;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

/// `pick` column values.
pub const PICK_WHOLE: u8 = 0;
pub const PICK_CLIP: u8 = 1;
pub const PICK_FRAMES: u8 = 2;

fn list_f64(name: &str) -> Field {
    Field::new(
        name,
        DataType::List(Arc::new(Field::new("item", DataType::Float64, false))),
        true,
    )
}

/// The trace schema (without metadata).
pub fn schema() -> Schema {
    use DataType::*;
    Schema::new(vec![
        Field::new("step", UInt64, false),
        Field::new("dp_rank", UInt32, false),
        Field::new("slot", UInt32, false),
        Field::new("position", UInt64, false),
        Field::new("epoch", UInt32, false),
        Field::new("aug_epoch", UInt32, false),
        Field::new("unit", UInt64, false),
        Field::new("copy", UInt32, false),
        Field::new("sample", UInt64, false),
        Field::new("span_start", Float64, false),
        Field::new("span_end", Float64, false),
        // Draws.
        Field::new("pick", UInt8, false),
        Field::new("clip_len", Float64, true),
        Field::new("keyframe_aligned", Boolean, true),
        Field::new("clip_u", Float64, true),
        list_f64("frame_u"),
        // Resolved times (null until the engine resolved the item).
        Field::new("start", Float64, true),
        Field::new("end", Float64, true),
        Field::new("short", Boolean, true),
        Field::new("on_keyframe", Boolean, true),
        list_f64("frame_times"),
    ])
}

struct Columns {
    step: UInt64Builder,
    dp_rank: UInt32Builder,
    slot: UInt32Builder,
    position: UInt64Builder,
    epoch: UInt32Builder,
    aug_epoch: UInt32Builder,
    unit: UInt64Builder,
    copy: UInt32Builder,
    sample: UInt64Builder,
    span_start: Float64Builder,
    span_end: Float64Builder,
    pick: UInt8Builder,
    clip_len: Float64Builder,
    keyframe_aligned: BooleanBuilder,
    clip_u: Float64Builder,
    frame_u: ListBuilder<Float64Builder>,
    start: Float64Builder,
    end: Float64Builder,
    short: BooleanBuilder,
    on_keyframe: BooleanBuilder,
    frame_times: ListBuilder<Float64Builder>,
}

impl Columns {
    fn new() -> Self {
        let list = || {
            ListBuilder::new(Float64Builder::new()).with_field(Arc::new(Field::new(
                "item",
                DataType::Float64,
                false,
            )))
        };
        Columns {
            step: UInt64Builder::new(),
            dp_rank: UInt32Builder::new(),
            slot: UInt32Builder::new(),
            position: UInt64Builder::new(),
            epoch: UInt32Builder::new(),
            aug_epoch: UInt32Builder::new(),
            unit: UInt64Builder::new(),
            copy: UInt32Builder::new(),
            sample: UInt64Builder::new(),
            span_start: Float64Builder::new(),
            span_end: Float64Builder::new(),
            pick: UInt8Builder::new(),
            clip_len: Float64Builder::new(),
            keyframe_aligned: BooleanBuilder::new(),
            clip_u: Float64Builder::new(),
            frame_u: list(),
            start: Float64Builder::new(),
            end: Float64Builder::new(),
            short: BooleanBuilder::new(),
            on_keyframe: BooleanBuilder::new(),
            frame_times: list(),
        }
    }

    fn finish(&mut self) -> Vec<ArrayRef> {
        vec![
            Arc::new(self.step.finish()),
            Arc::new(self.dp_rank.finish()),
            Arc::new(self.slot.finish()),
            Arc::new(self.position.finish()),
            Arc::new(self.epoch.finish()),
            Arc::new(self.aug_epoch.finish()),
            Arc::new(self.unit.finish()),
            Arc::new(self.copy.finish()),
            Arc::new(self.sample.finish()),
            Arc::new(self.span_start.finish()),
            Arc::new(self.span_end.finish()),
            Arc::new(self.pick.finish()),
            Arc::new(self.clip_len.finish()),
            Arc::new(self.keyframe_aligned.finish()),
            Arc::new(self.clip_u.finish()),
            Arc::new(self.frame_u.finish()),
            Arc::new(self.start.finish()),
            Arc::new(self.end.finish()),
            Arc::new(self.short.finish()),
            Arc::new(self.on_keyframe.finish()),
            Arc::new(self.frame_times.finish()),
        ]
    }
}

/// Writes a plan trace as an Arrow IPC file, in row batches of `batch_rows`.
pub struct TraceWriter {
    w: FileWriter<File>,
    schema: SchemaRef,
    cols: Columns,
    rows: usize,
    batch_rows: usize,
}

impl TraceWriter {
    /// Create `path`, recording `cfg` (and any `extra` key/values, e.g. dataset version) in the schema
    /// metadata.
    pub fn create(
        path: impl AsRef<Path>,
        cfg: &Config,
        extra: &[(&str, &str)],
    ) -> Result<Self, ArrowError> {
        let mut meta: HashMap<String, String> = [
            (
                "forebay_plan_version",
                env!("CARGO_PKG_VERSION").to_string(),
            ),
            ("seed", cfg.seed.to_string()),
            ("global_batch", cfg.global_batch.to_string()),
            ("shuffle_block", cfg.shuffle.block.to_string()),
            ("shuffle_window", cfg.shuffle.window.to_string()),
            ("sampler", format!("{:?}", cfg.sampler)),
            ("aug_epoch_offset", cfg.aug_epoch_offset.to_string()),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        for (k, v) in extra {
            meta.insert(k.to_string(), v.to_string());
        }
        let schema = Arc::new(schema().with_metadata(meta));
        let w = FileWriter::try_new(File::create(path)?, &schema)?;
        Ok(TraceWriter {
            w,
            schema,
            cols: Columns::new(),
            rows: 0,
            batch_rows: 64 * 1024,
        })
    }

    /// Record rank `dp_rank`'s `items` for `step`, with resolved times where known (same length as
    /// `items`, or empty).
    pub fn write(
        &mut self,
        step: u64,
        dp_rank: u32,
        items: &[Item],
        resolved: &[Option<Resolved>],
    ) -> Result<(), ArrowError> {
        assert!(resolved.is_empty() || resolved.len() == items.len());
        let c = &mut self.cols;
        for (slot, it) in items.iter().enumerate() {
            c.step.append_value(step);
            c.dp_rank.append_value(dp_rank);
            c.slot.append_value(slot as u32);
            c.position.append_value(it.position);
            c.epoch.append_value(it.epoch);
            c.aug_epoch.append_value(it.keys.aug_epoch);
            c.unit.append_value(it.unit);
            c.copy.append_value(it.copy);
            c.sample.append_value(it.span.sample);
            c.span_start.append_value(it.span.start);
            c.span_end.append_value(it.span.end);
            match &it.selection.pick {
                Pick::Whole => {
                    c.pick.append_value(PICK_WHOLE);
                    c.clip_len.append_null();
                    c.keyframe_aligned.append_null();
                    c.clip_u.append_null();
                    c.frame_u.append_null();
                }
                Pick::Clip { len, align, u } => {
                    c.pick.append_value(PICK_CLIP);
                    c.clip_len.append_value(*len);
                    c.keyframe_aligned.append_value(*align == Align::Keyframe);
                    c.clip_u.append_value(*u);
                    c.frame_u.append_null();
                }
                Pick::Frames(us) => {
                    c.pick.append_value(PICK_FRAMES);
                    c.clip_len.append_null();
                    c.keyframe_aligned.append_null();
                    c.clip_u.append_null();
                    c.frame_u.values().append_slice(us);
                    c.frame_u.append(true);
                }
            }
            match resolved.get(slot).and_then(|r| r.as_ref()) {
                Some(Resolved::Span {
                    start,
                    end,
                    short,
                    aligned,
                }) => {
                    c.start.append_value(*start);
                    c.end.append_value(*end);
                    c.short.append_value(*short);
                    c.on_keyframe.append_value(*aligned);
                    c.frame_times.append_null();
                }
                Some(Resolved::Frames(t)) => {
                    c.start.append_null();
                    c.end.append_null();
                    c.short.append_null();
                    c.on_keyframe.append_null();
                    c.frame_times.values().append_slice(t);
                    c.frame_times.append(true);
                }
                None => {
                    c.start.append_null();
                    c.end.append_null();
                    c.short.append_null();
                    c.on_keyframe.append_null();
                    c.frame_times.append_null();
                }
            }
            self.rows += 1;
        }
        if self.rows >= self.batch_rows {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), ArrowError> {
        if self.rows == 0 {
            return Ok(());
        }
        let batch = RecordBatch::try_new(self.schema.clone(), self.cols.finish())?;
        self.w.write(&batch)?;
        self.rows = 0;
        Ok(())
    }

    /// Flush and close the file.
    pub fn finish(mut self) -> Result<(), ArrowError> {
        self.flush()?;
        self.w.finish()
    }
}

/// An item table built elsewhere (Python, DuckDB, Polars) as an Arrow IPC file: one row per unit with
/// `sample` (uint64), `start` / `end` (float64 seconds; null end = to the end of the sample), and
/// optional `weight` (float64, repeats per epoch) and `bucket` (uint32) columns. Returns the table and
/// its weights (`None` without a weight column).
pub fn read_table(
    path: impl AsRef<Path>,
) -> Result<(crate::items::Table, Option<Vec<f64>>), ArrowError> {
    use arrow::array::{Array, AsArray};
    use arrow::datatypes::{Float64Type, UInt32Type, UInt64Type};
    let r = arrow::ipc::reader::FileReader::try_new(File::open(path)?, None)?;
    let mut t = crate::items::Table::default();
    let mut weights: Option<Vec<f64>> = None;
    for b in r {
        let b = b?;
        let col = |n: &str| {
            b.column_by_name(n)
                .ok_or_else(|| ArrowError::SchemaError(format!("item table has no `{n}` column")))
        };
        let cast = |a: &ArrayRef, t: &DataType| arrow::compute::cast(a, t);
        let sample = cast(col("sample")?, &DataType::UInt64)?;
        let start = cast(col("start")?, &DataType::Float64)?;
        let end = cast(col("end")?, &DataType::Float64)?;
        let (sample, start, end) = (
            sample.as_primitive::<UInt64Type>(),
            start.as_primitive::<Float64Type>(),
            end.as_primitive::<Float64Type>(),
        );
        if sample.null_count() + start.null_count() > 0 {
            return Err(ArrowError::InvalidArgumentError(
                "null sample or start".into(),
            ));
        }
        t.sample.extend(sample.values().iter());
        t.start.extend(start.values().iter());
        t.end.extend((0..end.len()).map(|i| {
            if end.is_null(i) {
                f64::INFINITY
            } else {
                end.value(i)
            }
        }));
        if let Ok(w) = col("weight") {
            let w = cast(w, &DataType::Float64)?;
            let w = w.as_primitive::<Float64Type>();
            weights
                .get_or_insert_with(Vec::new)
                .extend((0..w.len()).map(|i| if w.is_null(i) { 1.0 } else { w.value(i) }));
        }
        if let Ok(k) = col("bucket") {
            let k = cast(k, &DataType::UInt32)?;
            t.bucket
                .extend(k.as_primitive::<UInt32Type>().values().iter());
        }
    }
    if weights.as_ref().is_some_and(|w| w.len() != t.sample.len())
        || !(t.bucket.is_empty() || t.bucket.len() == t.sample.len())
    {
        return Err(ArrowError::InvalidArgumentError(
            "weight / bucket columns must be present in every batch".into(),
        ));
    }
    Ok((t, weights))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::items::{PerSample, Repeats};
    use crate::plan::Plan;
    use crate::sampler::Sampler;
    use crate::shuffle::Shuffle;
    use arrow::array::{Array, AsArray};
    use arrow::datatypes::{Float64Type, UInt64Type};
    use arrow::ipc::reader::FileReader;

    #[test]
    fn trace_round_trips() {
        let dir = std::env::temp_dir().join(format!("forebay-trace-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("trace.arrow");
        let mk = |sampler| Config {
            seed: 5,
            global_batch: 8,
            shuffle: Shuffle::GLOBAL,
            sampler,
            aug_epoch_offset: 0,
            draws: Default::default(),
        };
        let clips = Plan::new(
            PerSample(30),
            Repeats::once(30),
            mk(Sampler::Clip {
                len: 2.0,
                align: Align::Random,
            }),
        );
        let frames = Plan::new(
            PerSample(30),
            Repeats::once(30),
            mk(Sampler::Spread { n: 3, jitter: true }),
        );
        let mut w = TraceWriter::create(&path, clips.config(), &[("dataset", "t1@v7")]).unwrap();
        let mut want = Vec::new();
        for step in 0..5u64 {
            for rank in 0..2u64 {
                let items = clips.rank_batch(step, 2, rank);
                let res: Vec<_> = items
                    .iter()
                    .map(|i| (rank == 0).then(|| i.selection.resolve(10.0, None).unwrap()))
                    .collect();
                w.write(step, rank as u32, &items, &res).unwrap();
                want.extend(items.into_iter().zip(res));
            }
        }
        let fitems = frames.rank_batch(0, 1, 0);
        let fres: Vec<_> = fitems
            .iter()
            .map(|i| Some(i.selection.resolve(10.0, None).unwrap()))
            .collect();
        w.write(99, 0, &fitems, &fres).unwrap();
        w.finish().unwrap();

        let r = FileReader::try_new(File::open(&path).unwrap(), None).unwrap();
        let meta = r.schema().metadata().clone();
        assert_eq!(meta["seed"], "5");
        assert_eq!(meta["dataset"], "t1@v7");
        let batches: Vec<RecordBatch> = r.map(|b| b.unwrap()).collect();
        let b = arrow::compute::concat_batches(&batches[0].schema(), &batches).unwrap();
        assert_eq!(b.num_rows(), want.len() + fitems.len());
        let col = |n: &str| b.column_by_name(n).unwrap().clone();
        let unit = col("unit");
        let start = col("start");
        let u = col("clip_u");
        for (row, (it, res)) in want.iter().enumerate() {
            assert_eq!(unit.as_primitive::<UInt64Type>().value(row), it.unit);
            let Pick::Clip { u: draw, .. } = it.selection.pick else {
                panic!()
            };
            assert_eq!(u.as_primitive::<Float64Type>().value(row), draw);
            match res {
                Some(Resolved::Span { start: s, .. }) => {
                    assert_eq!(start.as_primitive::<Float64Type>().value(row), *s)
                }
                None => assert!(start.is_null(row)),
                _ => panic!(),
            }
        }
        // Frame rows: lists of draws and times.
        let last = b.num_rows() - 1;
        let ft = col("frame_times");
        let times = ft.as_list::<i32>().value(last);
        assert_eq!(times.len(), 3);
        assert_eq!(
            col("pick")
                .as_primitive::<arrow::datatypes::UInt8Type>()
                .value(last),
            PICK_FRAMES
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn item_table_from_arrow() {
        use crate::items::Units;
        use arrow::array::{Float64Array, UInt32Array, UInt64Array};
        let dir = std::env::temp_dir().join(format!("forebay-table-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("items.arrow");
        let schema = Arc::new(Schema::new(vec![
            Field::new("sample", DataType::UInt64, false),
            Field::new("start", DataType::Float64, false),
            Field::new("end", DataType::Float64, true),
            Field::new("weight", DataType::Float64, true),
            Field::new("bucket", DataType::UInt32, false),
        ]));
        let b = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from(vec![4, 4, 9])),
                Arc::new(Float64Array::from(vec![0.0, 12.5, 3.0])),
                Arc::new(Float64Array::from(vec![Some(2.0), Some(14.0), None])),
                Arc::new(Float64Array::from(vec![Some(1.5), None, Some(0.25)])),
                Arc::new(UInt32Array::from(vec![0, 0, 2])),
            ],
        )
        .unwrap();
        let mut w = FileWriter::try_new(File::create(&path).unwrap(), &schema).unwrap();
        w.write(&b).unwrap();
        w.finish().unwrap();
        let (t, weights) = read_table(&path).unwrap();
        assert_eq!(t.len(), 3);
        assert_eq!(t.unit(1).start, 12.5);
        assert_eq!(t.unit(2).end, f64::INFINITY);
        assert_eq!(t.bucket(2), 2);
        assert_eq!(weights.unwrap(), vec![1.5, 1.0, 0.25]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
