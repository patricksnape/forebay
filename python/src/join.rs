//! Joins of several lanes over one plan, resolved natively: the lanes share their groups through a [`JoinFeed`],
//! report their failed examples, and a [`Join`] settles every step's failures once and resolves every lane with the
//! same decision (`forebay_pipeline::join`).
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};

use forebay_audio::audio::{AudioBatch, AudioLane as ALane};
use forebay_boxes::engine::{BoxBatch, BoxLane as BLane};
use forebay_image::image::{ImageBatch, ImageLane as Lane};
use forebay_pipeline::join::{Join as Coordinator, Joined, RECOVERY_BYTES};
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
use pyo3::types::PyByteArray;

use forebay_runtime::decode::{DecodedStep, ValuePool};

use crate::boxes::{BoxLane, box_next};
use crate::decode::{DecodeLane, Lane as DLane};
use crate::delivery::{DeliveryStage, Error, Finish, Keys, Thread};
use crate::engine::{
    AudioLane, ImageLane, LaneTensor, TensorLane, Unattached, VideoLane, audio_next, closed, err,
    i64_buffer, image_next, parse_draws, tensor_next, video_next,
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
pub(crate) enum Part {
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
pub(crate) enum LaneError {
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

/// An engine's lane, which its Python object shares: None once closed.
type LaneRef<L> = Arc<Mutex<Option<L>>>;

/// A lane of the join. It holds no Python object, so any thread can take the join's steps.
enum Member {
    Image(LaneRef<Lane>),
    Tensor(LaneRef<TLane>),
    Decode(LaneRef<DLane>),
    Boxes(LaneRef<BLane>),
    Video(LaneRef<VLane>),
    Audio(LaneRef<ALane>),
}

enum Guard<'a> {
    Image(MutexGuard<'a, Option<Lane>>),
    Tensor(MutexGuard<'a, Option<TLane>>),
    Decode(MutexGuard<'a, Option<DLane>>),
    Boxes(MutexGuard<'a, Option<BLane>>),
    Video(MutexGuard<'a, Option<VLane>>),
    Audio(MutexGuard<'a, Option<ALane>>),
}

impl Member {
    fn lock(&self) -> Guard<'_> {
        match self {
            Member::Image(l) => Guard::Image(l.lock().unwrap()),
            Member::Tensor(l) => Guard::Tensor(l.lock().unwrap()),
            Member::Decode(l) => Guard::Decode(l.lock().unwrap()),
            Member::Boxes(l) => Guard::Boxes(l.lock().unwrap()),
            Member::Video(l) => Guard::Video(l.lock().unwrap()),
            Member::Audio(l) => Guard::Audio(l.lock().unwrap()),
        }
    }
}

/// A locked lane as the join's branch.
fn branch<'a>(
    guard: &'a mut Guard<'_>,
) -> Result<Box<dyn Branch<Parts, Error = LaneError> + 'a>, LaneError> {
    fn open<'a, L>(lane: &'a mut Option<L>, kind: &str) -> Result<&'a mut L, String> {
        lane.as_mut()
            .ok_or_else(|| format!("forebay: the {kind} engine is closed"))
    }
    Ok(match guard {
        Guard::Image(l) => {
            let l = open(l, "image").map_err(forebay_image::Error::Other)?;
            Box::new(Lift(BranchOf::new(l)))
        }
        Guard::Tensor(l) => {
            let l = open(l, "tensor").map_err(forebay_tensor::Error::Other)?;
            Box::new(Lift(BranchOf::new(l)))
        }
        Guard::Decode(l) => {
            let l = open(l, "decode").map_err(forebay_runtime::Error::Other)?;
            Box::new(Lift(BranchOf::new(&mut l.run)))
        }
        Guard::Boxes(l) => {
            let l = open(l, "box").map_err(forebay_boxes::Error::Other)?;
            Box::new(Lift(BranchOf::new(l)))
        }
        Guard::Video(l) => {
            let l = open(l, "video").map_err(forebay_video::Error::Other)?;
            Box::new(Lift(BranchOf::new(l)))
        }
        Guard::Audio(l) => {
            let l = open(l, "audio").map_err(forebay_audio::Error::Other)?;
            Box::new(Lift(BranchOf::new(l)))
        }
    })
}

/// A joined step: the join's decisions, each member's part, and each decode member's buffers.
type Step = (Joined, Parts, Vec<Arc<ValuePool>>);

/// The join's lanes and their coordinator.
struct Engines {
    members: Vec<Member>,
    join: Mutex<Coordinator>,
}

impl Engines {
    /// The next joined step. Called without the GIL.
    fn step(&self) -> Result<Step, forebay_pipeline::join::Error<LaneError>> {
        let locked = forebay_core::trace::span(c"join.lock");
        let mut join = self.join.lock().unwrap();
        let mut guards: Vec<Guard<'_>> = self.members.iter().map(Member::lock).collect();
        drop(locked);
        let pools = guards
            .iter()
            .filter_map(|g| match g {
                Guard::Decode(l) => l.as_ref().map(|l| l.run.buffers()),
                _ => None,
            })
            .collect();
        let mut branches = guards
            .iter_mut()
            .map(branch)
            .collect::<Result<Vec<_>, LaneError>>()?;
        let mut list: Vec<&mut dyn Branch<Parts, Error = LaneError>> =
            branches.iter_mut().map(|b| &mut **b as _).collect();
        let mut out = Parts(Vec::with_capacity(list.len()));
        let joined = join.step(list.as_mut_slice(), &mut out)?;
        Ok((joined, out, pools))
    }
}

/// A join's delivery thread, and the stops of the lanes it can wait for.
struct Delivering {
    thread: Thread,
    stops: Vec<Stop>,
}

impl Delivering {
    fn close(&self) {
        self.stops.iter().for_each(Stop::stop);
        self.thread.close();
    }
}

impl Drop for Delivering {
    fn drop(&mut self) {
        self.close();
    }
}

/// Lanes opened over one [`JoinFeed`], delivered as one step each: `next()` takes one batch of every lane, checks
/// they hold the same examples, settles their failures once (a failed example is replaced, whole, in every lane, or
/// the step follows `on_failure`) and returns `(step, [each lane's batch, as its own next() returns it], failures,
/// valid)`. The lanes keep their own `stop()` and `close()`. Trace spans: `join.lock` (taking the lanes), the
/// coordinator's (`forebay_pipeline::join`), and `join.export` (the parts as Python objects, the GIL held).
#[pyclass(module = "forebay._forebay")]
pub struct Join {
    /// Its delivery thread (`deliver`), which ends before the lanes.
    delivery: Unattached<Delivering>,
    /// (the last reference to a lane stops and joins its threads)
    engines: Unattached<Arc<Engines>>,
    /// The decode members, whose objects make their parts' Python values.
    decoders: Vec<Py<DecodeLane>>,
}

#[pymethods]
impl Join {
    #[new]
    #[pyo3(signature = (lanes, names, on_failure="replace", sets=None))]
    fn new(
        lanes: Vec<Bound<'_, PyAny>>,
        names: Vec<String>,
        on_failure: &str,
        sets: Option<PyRef<'_, crate::sets::SetPlanner>>,
    ) -> PyResult<Self> {
        if lanes.len() < 2 || lanes.len() != names.len() {
            return Err(PyValueError::new_err(
                "Join: two or more engines, each with a name",
            ));
        }
        let (mut decoders, mut stops) = (Vec::new(), Vec::new());
        let members = lanes
            .iter()
            .map(|l| {
                if let Ok(i) = l.cast::<ImageLane>() {
                    stops.push(i.borrow().stop.clone());
                    Ok(Member::Image(Arc::clone(&i.borrow().lane)))
                } else if let Ok(t) = l.cast::<TensorLane>() {
                    stops.push(t.borrow().stop.clone());
                    Ok(Member::Tensor(Arc::clone(&t.borrow().lane)))
                } else if let Ok(d) = l.cast::<DecodeLane>() {
                    decoders.push(d.clone().unbind());
                    Ok(Member::Decode(Arc::clone(&d.borrow().lane)))
                } else if let Ok(b) = l.cast::<BoxLane>() {
                    Ok(Member::Boxes(Arc::clone(&b.borrow().lane)))
                } else if let Ok(v) = l.cast::<VideoLane>() {
                    Ok(Member::Video(Arc::clone(&v.borrow().lane)))
                } else if let Ok(a) = l.cast::<AudioLane>() {
                    Ok(Member::Audio(Arc::clone(&a.borrow().lane)))
                } else {
                    Err(PyValueError::new_err(
                        "Join: an image, tensor, decode, box, video or audio engine opened with feed=",
                    ))
                }
            })
            .collect::<PyResult<Vec<_>>>()?;
        let fs = forebay_source::example::OnFailure::parse(on_failure).map_err(err)?;
        let set = sets.map(|p| {
            let plan = p.plan.clone();
            Box::new(move |s| plan.step(s).count as usize) as forebay_pipeline::join::SetRows
        });
        Ok(Join {
            delivery: Unattached::new(Delivering {
                thread: Thread::default(),
                stops,
            }),
            engines: Unattached::new(Arc::new(Engines {
                members,
                join: Mutex::new(
                    Coordinator::new(names, fs, Recovery::new(RECOVERY_BYTES)).with_sets(set),
                ),
            })),
            decoders,
        })
    }

    /// The next joined step: (step, each member's part, failures, real examples, slots delivered zeroed). The GIL
    /// is released while the lanes deliver.
    fn next(&self, py: Python<'_>) -> PyResult<NextJoined> {
        let (joined, parts, pools, made, draws) = match self.delivery.thread.next(py) {
            Some(b) => {
                let b = b.ok_or_else(|| closed("joined"))?.map_err(Error::raise)?;
                let (joined, pools) = b.joined.expect("a join's batch");
                (joined, b.parts, pools, b.made, Some(b.draws))
            }
            None => {
                let (joined, parts, pools) = py
                    .detach(|| self.engines.step())
                    .map_err(crate::failures::engine_err)?;
                (joined, parts.0, pools, Vec::new(), None)
            }
        };
        let _export = forebay_core::trace::span(c"join.export");
        let mut decoders = self.decoders.iter().zip(pools);
        let parts = parts
            .into_iter()
            .map(|p| {
                Ok(match p {
                    Part::Image(b) => image_next(py, b, None, Vec::new())
                        .into_pyobject(py)?
                        .into_any()
                        .unbind(),
                    Part::Tensor(b) => tensor_next(py, b, None)
                        .into_pyobject(py)?
                        .into_any()
                        .unbind(),
                    Part::Boxes(b) => box_next(py, b).into_pyobject(py)?.into_any().unbind(),
                    Part::Video(b) => video_next(py, b).into_pyobject(py)?.into_any().unbind(),
                    Part::Audio(b) => audio_next(py, b).into_pyobject(py)?.into_any().unbind(),
                    Part::Decode(s) => {
                        let (lane, pool) = decoders.next().expect("one decode engine per part");
                        lane.borrow(py).step_tuple(py, s, pool)?.into_any().unbind()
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
            made.into_iter()
                .map(|(n, t)| (n, LaneTensor::from(t)))
                .collect(),
            draws.map(|d| i64_buffer(py, d.into_iter().map(|k| k as i64)).unbind()),
        ))
    }

    /// Finish the steps on a thread of the join's own, as `ImageLane.deliver` does an engine's. Image and tensor
    /// engines only.
    #[pyo3(signature = (stages, *, draws, seed, trim, depth, most=1))]
    fn deliver(
        &self,
        stages: Vec<PyRef<'_, DeliveryStage>>,
        draws: &str,
        seed: u64,
        trim: bool,
        depth: usize,
        most: u64,
    ) -> PyResult<()> {
        let known = |m: &Member| matches!(m, Member::Image(_) | Member::Tensor(_));
        if !self.engines.members.iter().all(known) {
            return Err(PyValueError::new_err(
                "Join.deliver: image and tensor engines only",
            ));
        }
        let finish = Finish {
            keys: Keys {
                draws: parse_draws(draws)?,
                seed,
                most,
            },
            cut: trim,
            stages: &stages,
            depth,
        };
        let engines = Arc::clone(&self.engines);
        let next = move || {
            let (joined, parts, pools) = engines.step().map_err(Error::Join)?;
            Ok(Some((parts.0, Some((joined, pools)))))
        };
        self.delivery.thread.start(next, finish, Stop::default())
    }

    /// Each delivery stage's (name, host time in ns, batches) so far.
    fn stage_times(&self, py: Python<'_>) -> Vec<(String, u64, u64)> {
        self.delivery.thread.stage_times(py)
    }

    /// Stop the lanes and end the delivery thread. The lanes close after it.
    fn close(&self, py: Python<'_>) {
        py.detach(|| self.delivery.close());
    }
}

/// A joined step as `Join.next` returns it: (step, each member's part, failures, real examples, slots delivered
/// zeroed, the columns stages added, draw keys as an int64 buffer (from a delivery thread)).
type NextJoined = (
    u64,
    Vec<Py<PyAny>>,
    usize,
    u64,
    Vec<usize>,
    Vec<(String, LaneTensor)>,
    Option<Py<PyByteArray>>,
);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<JoinFeed>()?;
    m.add_class::<Join>()?;
    Ok(())
}
