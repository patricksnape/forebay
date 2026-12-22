//! Joins of several lanes over one plan, resolved natively: the lanes share their groups through a [`JoinFeed`],
//! report their failed examples, and a [`Join`] settles every step's failures once and resolves every lane with the
//! same decision (`forebay_pipeline::join`).
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use forebay_audio::audio::{AudioBatch, AudioLane as ALane};
use forebay_boxes::engine::{BoxBatch, BoxLane as BLane};
use forebay_image::image::{ImageBatch, ImageLane as Lane};
use forebay_pipeline::join::{Join as Coordinator, RECOVERY_BYTES};
use forebay_plan::WindowPlan;
use forebay_runtime::group::{PlanFeed, RowGroups, RowSelection};
use forebay_source::{
    Branch, BranchOf, Decision, Export, Feed, Group, Recovery, Staged, Stop, Tap, fanout,
};
use forebay_tensor::tensor::{TensorBatch, TensorLane as TLane};
use forebay_video::video::{
    ClipGroups, ClipJoining, ClipSelection, VideoBatch, VideoLane as VLane,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use forebay_runtime::decode::{DecodedStep, ItemRunner};

use crate::boxes::{BoxLane, box_next};
use crate::decode::{DecodeLane, Lane as DLane};
use crate::engine::{
    AudioLane, ImageLane, TensorLane, VideoLane, audio_next, err, image_next, tensor_next,
    video_next,
};

type RowFeed = PlanFeed<RowGroups>;

/// The groups of one plan, shared by the lanes of a join: each lane opened with `feed=` takes its own tap, and every
/// group is planned once. A window plan is built once too: the first lane's, which every later lane reads
/// ([`JoinFeed::window`]). Every lane must plan the same first group, its window batch included (checked as each
/// lane opens). The rows engines share row groups; the video lanes of several cameras share their clip groups.
#[pyclass(module = "forebay._forebay", frozen)]
pub struct JoinFeed {
    state: Mutex<FeedState>,
}

struct FeedState {
    branches: usize,
    shared: Option<Shared>,
}

/// The groups the first lane planned, and the taps left for the later lanes.
enum Shared {
    Rows {
        first: Group<RowSelection>,
        /// The first lane's window plan.
        window: Option<Arc<WindowPlan>>,
        taps: VecDeque<Tap<RowFeed>>,
    },
    Clips {
        first: Group<ClipSelection>,
        taps: VecDeque<Tap<ClipGroups>>,
    },
}

#[pymethods]
impl JoinFeed {
    #[new]
    fn new(branches: usize) -> PyResult<Self> {
        if branches < 2 {
            return Err(PyValueError::new_err(
                "JoinFeed: a join has at least two engines",
            ));
        }
        Ok(JoinFeed {
            state: Mutex::new(FeedState {
                branches,
                shared: None,
            }),
        })
    }
}

fn mixed() -> String {
    "join: an engine that reads clips and an engine that reads rows share one feed".into()
}

impl JoinFeed {
    /// The window plan of the lanes already opened (the first lane's), for the next lane to read.
    pub(crate) fn window(&self) -> Option<Arc<WindowPlan>> {
        match &self.state.lock().unwrap().shared {
            Some(Shared::Rows { window, .. }) => window.clone(),
            _ => None,
        }
    }

    fn more(branches: usize) -> String {
        format!("join: more engines than the feed's {branches}")
    }

    /// The next lane's tap. `check` is the lane's own feed: its first group must be the first lane's. The first
    /// lane's `feed` becomes the shared one.
    pub(crate) fn tap(
        &self,
        mut check: RowFeed,
        feed: RowFeed,
    ) -> forebay_runtime::Result<Tap<RowFeed>> {
        let g = check.take_group()?;
        let mut st = self.state.lock().unwrap();
        let branches = st.branches;
        let other = forebay_runtime::Error::Other;
        match &mut st.shared {
            None => {
                let window = feed.plan().window().cloned();
                let mut taps: VecDeque<_> = fanout(feed, branches).into();
                let tap = taps
                    .pop_front()
                    .ok_or_else(|| other(Self::more(branches)))?;
                st.shared = Some(Shared::Rows {
                    first: g,
                    window,
                    taps,
                });
                Ok(tap)
            }
            Some(Shared::Rows { first: f, taps, .. }) => {
                let same = f.step == g.step
                    && f.slots == g.slots
                    && f.valid_prefix == g.valid_prefix
                    && f.selection.rows() == g.selection.rows()
                    && f.selection.positions() == g.selection.positions()
                    && f.selection.window == g.selection.window;
                if !same {
                    return Err(other(format!(
                        "join: an engine plans step {} with rows {:?}, the first engine step {} with rows {:?}",
                        g.step,
                        g.selection.rows(),
                        f.step,
                        f.selection.rows()
                    )));
                }
                taps.pop_front().ok_or_else(|| other(Self::more(branches)))
            }
            Some(Shared::Clips { .. }) => Err(other(mixed())),
        }
    }
}

impl forebay_runtime::decode::Joining for JoinFeed {
    fn tap(&self, check: RowFeed, feed: RowFeed) -> forebay_runtime::Result<Tap<RowFeed>> {
        JoinFeed::tap(self, check, feed)
    }
}

impl ClipJoining for JoinFeed {
    fn tap(&self, mut check: ClipGroups, feed: ClipGroups) -> Result<Tap<ClipGroups>, String> {
        let g = check.take_group().map_err(|e| e.to_string())?;
        let mut st = self.state.lock().unwrap();
        let branches = st.branches;
        match &mut st.shared {
            None => {
                let mut taps: VecDeque<_> = fanout(feed, branches).into();
                let tap = taps.pop_front().ok_or_else(|| Self::more(branches))?;
                st.shared = Some(Shared::Clips { first: g, taps });
                Ok(tap)
            }
            Some(Shared::Clips { first: f, taps }) => {
                if f.step != g.step || !f.selection.same(&g.selection) {
                    let rows = |s: &ClipSelection| {
                        s.0.iter()
                            .map(|(_, it, _)| it.span.sample)
                            .collect::<Vec<_>>()
                    };
                    return Err(format!(
                        "join: a video engine plans step {} with rows {:?}, the first engine step {} with rows {:?}",
                        g.step,
                        rows(&g.selection),
                        f.step,
                        rows(&f.selection)
                    ));
                }
                taps.pop_front().ok_or_else(|| Self::more(branches))
            }
            Some(Shared::Rows { .. }) => Err(mixed()),
        }
    }
}

/// A lane's `feed=`: only a lane that reports its failures takes part in a join.
pub(crate) fn shared<'a>(
    feed: Option<&'a Bound<'_, JoinFeed>>,
    report_failures: bool,
) -> PyResult<Option<&'a JoinFeed>> {
    match feed {
        Some(_) if !report_failures => Err(PyValueError::new_err(
            "an engine in a join (feed=) reports its failures (report_failures=True)",
        )),
        Some(f) => Ok(Some(f.get())),
        None => Ok(None),
    }
}

/// The resolved parts of a joined step, in lane order.
pub(crate) struct Parts(Vec<Part>);

// (held on the stack for one step: boxing the image batch would allocate per step)
#[allow(clippy::large_enum_variant)]
enum Part {
    Image(ImageBatch),
    Tensor(TensorBatch),
    Decode(DecodedStep),
    Boxes(BoxBatch),
    Video(VideoBatch),
    Audio(AudioBatch),
}

impl Export<Parts> for AudioBatch {
    type Error = forebay_audio::Error;

    fn export(self, out: &mut Parts) -> forebay_audio::Result<()> {
        out.0.push(Part::Audio(self));
        Ok(())
    }
}

impl Export<Parts> for VideoBatch {
    type Error = forebay_video::Error;

    fn export(self, out: &mut Parts) -> forebay_video::Result<()> {
        out.0.push(Part::Video(self));
        Ok(())
    }
}

impl Export<Parts> for BoxBatch {
    type Error = forebay_boxes::Error;

    fn export(self, out: &mut Parts) -> forebay_boxes::Result<()> {
        out.0.push(Part::Boxes(self));
        Ok(())
    }
}

impl Export<Parts> for ImageBatch {
    type Error = forebay_image::Error;

    fn export(self, out: &mut Parts) -> forebay_image::Result<()> {
        out.0.push(Part::Image(self));
        Ok(())
    }
}

impl Export<Parts> for DecodedStep {
    type Error = forebay_runtime::Error;

    fn export(self, out: &mut Parts) -> forebay_runtime::Result<()> {
        out.0.push(Part::Decode(self));
        Ok(())
    }
}

impl Export<Parts> for TensorBatch {
    type Error = forebay_tensor::Error;

    fn export(self, out: &mut Parts) -> forebay_tensor::Result<()> {
        out.0.push(Part::Tensor(self));
        Ok(())
    }
}

/// A joined lane's error: an image, tensor, decode or box lane's, displayed as the lane's own.
#[derive(Debug)]
enum LaneError {
    Image(forebay_image::Error),
    Tensor(forebay_tensor::Error),
    Decode(forebay_runtime::Error),
    Boxes(forebay_boxes::Error),
    Video(forebay_video::Error),
    Audio(forebay_audio::Error),
}

impl std::error::Error for LaneError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(match self {
            LaneError::Image(e) => e,
            LaneError::Tensor(e) => e,
            LaneError::Decode(e) => e,
            LaneError::Boxes(e) => e,
            LaneError::Video(e) => e,
            LaneError::Audio(e) => e,
        })
    }
}

impl From<forebay_audio::Error> for LaneError {
    fn from(e: forebay_audio::Error) -> Self {
        LaneError::Audio(e)
    }
}

impl From<forebay_video::Error> for LaneError {
    fn from(e: forebay_video::Error) -> Self {
        LaneError::Video(e)
    }
}

impl From<forebay_boxes::Error> for LaneError {
    fn from(e: forebay_boxes::Error) -> Self {
        LaneError::Boxes(e)
    }
}

impl std::fmt::Display for LaneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LaneError::Image(e) => e.fmt(f),
            LaneError::Tensor(e) => e.fmt(f),
            LaneError::Decode(e) => e.fmt(f),
            LaneError::Boxes(e) => e.fmt(f),
            LaneError::Video(e) => e.fmt(f),
            LaneError::Audio(e) => e.fmt(f),
        }
    }
}

impl From<forebay_runtime::Error> for LaneError {
    fn from(e: forebay_runtime::Error) -> Self {
        LaneError::Decode(e)
    }
}

impl From<forebay_image::Error> for LaneError {
    fn from(e: forebay_image::Error) -> Self {
        LaneError::Image(e)
    }
}

impl From<forebay_tensor::Error> for LaneError {
    fn from(e: forebay_tensor::Error) -> Self {
        LaneError::Tensor(e)
    }
}

/// A step every example of which failed (`forebay_source::Error::Lost`), as an image lane reports it.
impl From<forebay_source::Error> for LaneError {
    fn from(e: forebay_source::Error) -> Self {
        LaneError::Image(e.into())
    }
}

/// A lane's branch with its errors as [`LaneError`]s, so lanes of different error types share one join.
struct Lift<B>(B);

impl<B: Branch<Parts>> Branch<Parts> for Lift<B>
where
    LaneError: From<B::Error>,
{
    type Error = LaneError;

    fn stage(&mut self) -> Result<Staged<'_>, LaneError> {
        Ok(self.0.stage()?)
    }

    fn resolve_into(
        &mut self,
        d: Decision<'_>,
        cx: &mut Recovery,
        out: &mut Parts,
    ) -> Result<(), LaneError> {
        Ok(self.0.resolve_into(d, cx, out)?)
    }

    fn retire(&mut self) {
        self.0.retire();
    }

    fn stop_handle(&self) -> Stop {
        self.0.stop_handle()
    }

    fn finish(&mut self) -> Result<(), LaneError> {
        Ok(self.0.finish()?)
    }
}

enum Member {
    Image(Py<ImageLane>),
    Tensor(Py<TensorLane>),
    Decode(Py<DecodeLane>),
    Boxes(Py<BoxLane>),
    Video(Py<VideoLane>),
    Audio(Py<AudioLane>),
}

enum LaneLock<'a> {
    Image(&'a Mutex<Option<Lane>>),
    Tensor(&'a Mutex<Option<TLane>>),
    Decode(&'a Mutex<Option<DLane>>),
    Boxes(&'a Mutex<Option<BLane>>),
    Video(&'a Mutex<Option<VLane>>),
    Audio(&'a Mutex<Option<ALane>>),
}

enum Guard<'a> {
    Image(std::sync::MutexGuard<'a, Option<Lane>>),
    Tensor(std::sync::MutexGuard<'a, Option<TLane>>),
    Decode(std::sync::MutexGuard<'a, Option<DLane>>),
    Boxes(std::sync::MutexGuard<'a, Option<BLane>>),
    Video(std::sync::MutexGuard<'a, Option<VLane>>),
    Audio(std::sync::MutexGuard<'a, Option<ALane>>),
}

#[allow(clippy::large_enum_variant)]
enum Adapter<'a> {
    Image(Lift<BranchOf<'a, Lane>>),
    Tensor(Lift<BranchOf<'a, TLane>>),
    Decode(Lift<BranchOf<'a, Box<dyn ItemRunner>>>),
    Boxes(Lift<BranchOf<'a, BLane>>),
    Video(Lift<BranchOf<'a, VLane>>),
    Audio(Lift<BranchOf<'a, ALane>>),
}

/// Lanes opened over one [`JoinFeed`], delivered as one step each: `next()` takes one batch of every lane, checks
/// they hold the same examples, settles their failures once (a failed example is replaced, whole, in every lane, or
/// the step follows `on_failure`) and returns `(step, [each lane's batch, as its own next() returns it], failures,
/// valid)`. The lanes keep their own `stop()` and `close()`. Trace spans: `join.lock` (taking the lanes), the
/// coordinator's (`forebay_pipeline::join`), and `join.export` (the parts as Python objects, the GIL held).
#[pyclass(module = "forebay._forebay")]
pub struct Join {
    members: Vec<Member>,
    join: Mutex<Coordinator>,
}

#[pymethods]
impl Join {
    #[new]
    #[pyo3(signature = (lanes, names, on_failure="replace"))]
    fn new(lanes: Vec<Bound<'_, PyAny>>, names: Vec<String>, on_failure: &str) -> PyResult<Self> {
        if lanes.len() < 2 || lanes.len() != names.len() {
            return Err(PyValueError::new_err(
                "Join: two or more engines, each with a name",
            ));
        }
        let members = lanes
            .iter()
            .map(|l| {
                if let Ok(i) = l.cast::<ImageLane>() {
                    Ok(Member::Image(i.clone().unbind()))
                } else if let Ok(t) = l.cast::<TensorLane>() {
                    Ok(Member::Tensor(t.clone().unbind()))
                } else if let Ok(d) = l.cast::<DecodeLane>() {
                    Ok(Member::Decode(d.clone().unbind()))
                } else if let Ok(b) = l.cast::<BoxLane>() {
                    Ok(Member::Boxes(b.clone().unbind()))
                } else if let Ok(v) = l.cast::<VideoLane>() {
                    Ok(Member::Video(v.clone().unbind()))
                } else if let Ok(a) = l.cast::<AudioLane>() {
                    Ok(Member::Audio(a.clone().unbind()))
                } else {
                    Err(PyValueError::new_err(
                        "Join: an image, tensor, decode, box, video or audio engine opened with feed=",
                    ))
                }
            })
            .collect::<PyResult<Vec<_>>>()?;
        let fs = forebay_source::example::OnFailure::parse(on_failure).map_err(err)?;
        Ok(Join {
            members,
            join: Mutex::new(Coordinator::new(names, fs, Recovery::new(RECOVERY_BYTES))),
        })
    }

    /// The next joined step: (step, each member's part, failures, real examples, slots delivered zeroed). The GIL
    /// is released while the lanes deliver.
    fn next(&self, py: Python<'_>) -> PyResult<NextJoined> {
        enum Ref<'py> {
            Image(PyRef<'py, ImageLane>),
            Tensor(PyRef<'py, TensorLane>),
            Decode(PyRef<'py, DecodeLane>),
            Boxes(PyRef<'py, BoxLane>),
            Video(PyRef<'py, VideoLane>),
            Audio(PyRef<'py, AudioLane>),
        }
        let refs: Vec<Ref<'_>> = self
            .members
            .iter()
            .map(|m| match m {
                Member::Image(p) => Ref::Image(p.bind(py).borrow()),
                Member::Tensor(p) => Ref::Tensor(p.bind(py).borrow()),
                Member::Decode(p) => Ref::Decode(p.bind(py).borrow()),
                Member::Boxes(p) => Ref::Boxes(p.bind(py).borrow()),
                Member::Video(p) => Ref::Video(p.bind(py).borrow()),
                Member::Audio(p) => Ref::Audio(p.bind(py).borrow()),
            })
            .collect();
        // (each member's lane, in member order)
        let locks: Vec<LaneLock<'_>> = refs
            .iter()
            .map(|r| match r {
                Ref::Image(l) => LaneLock::Image(&l.lane),
                Ref::Tensor(l) => LaneLock::Tensor(&l.lane),
                Ref::Decode(l) => LaneLock::Decode(&l.lane),
                Ref::Boxes(l) => LaneLock::Boxes(&l.lane),
                Ref::Video(l) => LaneLock::Video(&l.lane),
                Ref::Audio(l) => LaneLock::Audio(&l.lane),
            })
            .collect();
        let join = &self.join;
        let (joined, parts, pools) = py
            .detach(|| {
                let locked = forebay_core::trace::span(c"join.lock");
                let mut join = join.lock().unwrap();
                let mut guards: Vec<Guard<'_>> = locks
                    .iter()
                    .map(|l| match l {
                        LaneLock::Image(m) => Guard::Image(m.lock().unwrap()),
                        LaneLock::Tensor(m) => Guard::Tensor(m.lock().unwrap()),
                        LaneLock::Decode(m) => Guard::Decode(m.lock().unwrap()),
                        LaneLock::Boxes(m) => Guard::Boxes(m.lock().unwrap()),
                        LaneLock::Video(m) => Guard::Video(m.lock().unwrap()),
                        LaneLock::Audio(m) => Guard::Audio(m.lock().unwrap()),
                    })
                    .collect();
                drop(locked);
                let closed = |kind: &str| format!("forebay: the {kind} engine is closed");
                // (each decode lane's buffers, for the values its part hands to Python)
                let pools: Vec<_> = guards
                    .iter()
                    .filter_map(|g| match g {
                        Guard::Decode(l) => l.as_ref().map(|l| l.run.buffers()),
                        _ => None,
                    })
                    .collect();
                let mut adapters: Vec<Adapter<'_>> = guards
                    .iter_mut()
                    .map(|g| {
                        Ok(match g {
                            Guard::Image(l) => Adapter::Image(Lift(BranchOf::new(
                                l.as_mut()
                                    .ok_or_else(|| forebay_image::Error::Other(closed("image")))?,
                            ))),
                            Guard::Tensor(l) => {
                                Adapter::Tensor(Lift(BranchOf::new(l.as_mut().ok_or_else(
                                    || forebay_tensor::Error::Other(closed("tensor")),
                                )?)))
                            }
                            Guard::Decode(l) => Adapter::Decode(Lift(BranchOf::new(
                                &mut l
                                    .as_mut()
                                    .ok_or_else(|| forebay_runtime::Error::Other(closed("decode")))?
                                    .run,
                            ))),
                            Guard::Boxes(l) => Adapter::Boxes(Lift(BranchOf::new(
                                l.as_mut()
                                    .ok_or_else(|| forebay_boxes::Error::Other(closed("box")))?,
                            ))),
                            Guard::Video(l) => Adapter::Video(Lift(BranchOf::new(
                                l.as_mut()
                                    .ok_or_else(|| forebay_video::Error::Other(closed("video")))?,
                            ))),
                            Guard::Audio(l) => Adapter::Audio(Lift(BranchOf::new(
                                l.as_mut()
                                    .ok_or_else(|| forebay_audio::Error::Other(closed("audio")))?,
                            ))),
                        })
                    })
                    .collect::<Result<_, LaneError>>()?;
                let mut list: Vec<&mut dyn Branch<Parts, Error = LaneError>> = adapters
                    .iter_mut()
                    .map(|a| match a {
                        Adapter::Image(b) => b as &mut dyn Branch<Parts, Error = LaneError>,
                        Adapter::Tensor(b) => b as &mut dyn Branch<Parts, Error = LaneError>,
                        Adapter::Decode(b) => b as &mut dyn Branch<Parts, Error = LaneError>,
                        Adapter::Boxes(b) => b as &mut dyn Branch<Parts, Error = LaneError>,
                        Adapter::Video(b) => b as &mut dyn Branch<Parts, Error = LaneError>,
                        Adapter::Audio(b) => b as &mut dyn Branch<Parts, Error = LaneError>,
                    })
                    .collect();
                let mut out = Parts(Vec::with_capacity(list.len()));
                let joined = join.step(list.as_mut_slice(), &mut out)?;
                Ok::<_, forebay_pipeline::join::Error<LaneError>>((joined, out, pools))
            })
            .map_err(crate::failures::engine_err)?;
        let _export = forebay_core::trace::span(c"join.export");
        let mut pools = pools.into_iter();
        let decoders = refs.iter().filter_map(|r| match r {
            Ref::Decode(l) => Some(l),
            _ => None,
        });
        let mut decoders = decoders;
        let parts = parts
            .0
            .into_iter()
            .map(|p| {
                Ok(match p {
                    Part::Image(b) => image_next(py, b, None)
                        .into_pyobject(py)?
                        .into_any()
                        .unbind(),
                    Part::Tensor(b) => tensor_next(py, b).into_pyobject(py)?.into_any().unbind(),
                    Part::Boxes(b) => box_next(py, b).into_pyobject(py)?.into_any().unbind(),
                    Part::Video(b) => video_next(py, b).into_pyobject(py)?.into_any().unbind(),
                    Part::Audio(b) => audio_next(py, b).into_pyobject(py)?.into_any().unbind(),
                    Part::Decode(s) => {
                        let lane = decoders.next().expect("one decode engine per decode part");
                        let pool = pools.next().expect("one value pool per decode engine");
                        lane.step_tuple(py, s, pool)?.into_any().unbind()
                    }
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok((
            joined.key.step,
            parts,
            joined.failures,
            joined.valid as u64,
            joined.zeroed,
        ))
    }
}

/// A joined step as `Join.next` returns it: (step, each member's part, failures, real examples, slots delivered
/// zeroed).
type NextJoined = (u64, Vec<Py<PyAny>>, usize, u64, Vec<usize>);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<JoinFeed>()?;
    m.add_class::<Join>()?;
    Ok(())
}
