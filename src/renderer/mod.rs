//! The renderer takes a [`Scene`] as input, renders it and reports [`RenderProgress`]
//!
//! A running render also takes [`SceneUpdate`]s, and applies each at the next
//! batch boundary for what that part of the scene costs to change: a new
//! sample count may cost nothing, a new camera a restart, and a moved mesh a
//! re-bake of that mesh and nothing else.

use crate::hittable::Hittable;
use crate::post::PostProcessor;
use crate::util::submit_gate;
use std::collections::{HashMap, VecDeque};
use std::error::Error;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use crate::camera::{Camera, CameraConfig};
use crate::geo::vec3::Vec3;
use crate::hittable::Hittables;
use crate::post::PostProcessors;
use crate::renderer::gpu_data::{GpuCamera, GpuRenderConfig};
use crate::renderer::scene_flattener::Features;
#[cfg(test)]
use crate::renderer::scene_flattener::SceneData;
use crate::renderer::world_buffers::GpuWorld;
use crate::util::gpu_timing::{GpuTimer, report_dispatch};
use crate::util::wgpu_util::{
    add_compute_pass_2d, bind_group, bind_group_layout, compute_pipeline, sampler_binding,
    shader_module_with_luminance, storage_binding, texture_binding, uniform_binding,
};
use simple_error::SimpleError;
use wgpu::BufferUsages;

pub mod dielectric_energy;
pub mod gpu_data;
#[cfg(test)]
mod sampler_test;
pub mod scene_flattener;
#[cfg(test)]
mod specialisation_test;
#[cfg(test)]
mod update_test;
mod world_buffers;

/// How the tracer is compiled when it is not compiled as a reference.
///
/// Neither is a [`RenderConfig`] field: next-event estimation does not change
/// what the image converges to, and the firefly clamp is a bias documented in
/// LIMITATIONS.md. The one thing that reaches for them is
/// [`Renderer::bsdf_only_reference`].
const SHIPPED_ESTIMATOR: Estimator = Estimator {
    nee_enabled: true,
    clamping_threshold: 10.,
};

/// The two things that decide what a sample carries, as opposed to how fast it
/// is computed. Everything in [`Specialisation`] leaves the samples alone; both
/// of these change them, which is why they are apart from it.
#[derive(Clone, Copy)]
struct Estimator {
    /// Whether direct lighting is estimated with an explicit shadow ray and
    /// weighed against the BSDF sample, or left for the BSDF sample to find.
    nee_enabled: bool,
    /// Ceiling on the indirect radiance one sample may carry.
    /// `ray_trace.wgsl` documents what the shipped value buys.
    clamping_threshold: f32,
}

/// What the tracer is compiled against for one scene.
///
/// Every field is a fact about the world being traced, so it reaches the
/// shader as an override constant rather than a uniform: naga substitutes
/// overrides before emitting SPIR-V, so a `false` deletes the branch it guards.
/// Each flag removes a branch the scene could never have taken, so none of them
/// changes a sample -- the invariant `specialisation_test` holds the whole
/// thing to.
///
/// A world update that changes any of them takes a pipeline compiled for the
/// new set, from [`Renderer`]'s cache when it has been seen before. There is no
/// reusing a pipeline compiled for a superset: a stale rough-dielectric arm
/// alone takes `test_scene` from 128 to 168 VGPRs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Specialisation {
    has_spheres: bool,
    has_quads: bool,
    /// See [`SceneData::prim_refs_are_identity`](scene_flattener::SceneData::prim_refs_are_identity),
    /// which this agrees with.
    identity_prim_refs: bool,
    has_blends: bool,
    has_metal: bool,
    has_dielectrics: bool,
    /// Whether any dielectric is rough, which is what the microfacet arm costs
    /// its occupancy for. See the override's note in `ray_trace.wgsl`.
    has_rough_dielectrics: bool,
    has_textures: bool,
    has_normal_maps: bool,
    /// Whether next-event estimation has anything to sample. The count itself
    /// is a uniform, so adding a light to a lit scene compiles nothing.
    has_lights: bool,
}

impl Specialisation {
    fn from_features(f: Features, light_count: u32) -> Self {
        Specialisation {
            has_spheres: f.has(Features::SPHERES),
            has_quads: f.has(Features::QUADS),
            identity_prim_refs: !f.has(Features::SPHERES) && !f.has(Features::QUADS),
            has_blends: f.has(Features::BLENDS),
            has_metal: f.has(Features::METAL),
            has_dielectrics: f.has(Features::DIELECTRICS),
            has_rough_dielectrics: f.has(Features::ROUGH_DIELECTRICS),
            has_textures: f.has(Features::TEXTURES),
            has_normal_maps: f.has(Features::NORMAL_MAPS),
            has_lights: light_count > 0,
        }
    }

    #[cfg(test)]
    fn from_scene_data(data: &SceneData) -> Self {
        Self::from_features(data.features, data.lights.len() as u32)
    }

    /// The tracer with nothing stripped: every branch left in, which is what
    /// the defaults in `ray_trace.wgsl` already are.
    #[cfg(test)]
    fn unspecialised() -> Self {
        Specialisation {
            has_spheres: true,
            has_quads: true,
            identity_prim_refs: false,
            has_blends: true,
            has_metal: true,
            has_dielectrics: true,
            has_rough_dielectrics: true,
            has_textures: true,
            has_normal_maps: true,
            has_lights: true,
        }
    }

    /// The override constants `ray_trace.wgsl` declares, in the form
    /// `PipelineCompilationOptions` wants them. A `bool` override takes any
    /// non-zero value as true.
    fn constants(
        &self,
        width: u32,
        height: u32,
        low_discrepancy: bool,
        estimator: Estimator,
        writes_guide: bool,
    ) -> Vec<(&'static str, f64)> {
        let flag = |b: bool| if b { 1. } else { 0. };
        vec![
            ("width", width as f64),
            ("height", height as f64),
            ("has_lights", flag(self.has_lights)),
            ("has_spheres", flag(self.has_spheres)),
            ("has_quads", flag(self.has_quads)),
            ("identity_prim_refs", flag(self.identity_prim_refs)),
            ("has_blends", flag(self.has_blends)),
            ("has_metal", flag(self.has_metal)),
            ("has_dielectrics", flag(self.has_dielectrics)),
            ("has_rough_dielectrics", flag(self.has_rough_dielectrics)),
            ("has_textures", flag(self.has_textures)),
            ("has_normal_maps", flag(self.has_normal_maps)),
            ("nee_enabled", flag(estimator.nee_enabled)),
            ("clamping_threshold", estimator.clamping_threshold as f64),
            ("low_discrepancy", flag(low_discrepancy)),
            ("writes_guide", flag(writes_guide)),
        ]
    }
}

///Input to the ray tracer for how the image should be rendered
#[derive(Clone, Debug, PartialEq)]
pub struct RenderConfig {
    /// Width in pixels of the rendered image
    pub width: usize,
    /// Height in pixels of the rendered image
    pub height: usize,
    /// Number of times each pixel should be sampled
    pub samples_per_pixel: u32,
    /// Maximum number of ray bounces before a path is cut off.
    pub max_depth: u32,
    /// Samples traced per GPU dispatch, used as the starting point and the
    /// upper bound for the batch size.
    ///
    /// Larger batches amortise dispatch overhead and collapse the per-sample
    /// read-modify-write of the accumulation buffer, at the cost of coarser
    /// progress reporting and slower response to camera changes. The renderer
    /// tunes the actual size down from here to keep a single dispatch within
    /// `TARGET_DISPATCH`, and traces a sample that alone takes longer in
    /// bands of rows, a dispatch each.
    pub samples_per_batch: u32,
    /// Minimum samples a pixel must accumulate before adaptive sampling can
    /// consider it converged.
    ///
    /// Skipping is effectively permanent -- a pixel that stops sampling can no
    /// longer revise the variance estimate that silenced it -- so this wants to
    /// be high enough that the estimate is trustworthy. Set above
    /// `samples_per_pixel` to disable adaptive sampling.
    pub min_samples_per_pixel: u32,
    /// Relative standard-error threshold below which a pixel is considered
    /// converged and skipped by adaptive sampling. Lower is stricter: less
    /// noise tolerated, less speedup gained.
    ///
    /// This is the render's noise floor, not merely a speed knob. Skipping is
    /// permanent, so a pixel retires holding whatever error it had when it
    /// passed this test, and more `samples_per_pixel` only retires more pixels
    /// sooner. Measured on the 200x100 test scene against a 32k-spp reference,
    /// the relative RMSE at 0.05 sat flat at 0.059 / 0.057 / 0.058 for 1024 /
    /// 4096 / 16384 spp, where the same renders with adaptive sampling off ran
    /// 0.037 / 0.018 / 0.007.
    ///
    /// At the 0.01 default the floor lands below what 4096 spp reaches anyway
    /// (0.021 against 0.020 with adaptive sampling off), for roughly 2x the
    /// time of 0.05; stricter than that buys nothing. A retired pixel still
    /// carries 0.4 to 0.8 code values of grain, which is the denoiser's job.
    /// Adaptive sampling earns its keep in the interactive viewport rather than
    /// in a long offline render.
    pub variance_threshold: f32,
    /// Whether samples are drawn from an Owen-scrambled Sobol sequence rather
    /// than from white noise.
    ///
    /// An override constant, so switching it off costs nothing at run time. It
    /// changes only how many samples the converged image takes, not what it is.
    /// Off is for measuring what it buys; see `sampler_convergence_sweep`.
    ///
    /// One second-order cost, recorded in LIMITATIONS.md: low-discrepancy
    /// samples are negatively correlated, so the Welford estimator behind
    /// adaptive sampling overstates the variance of the mean and retires each
    /// pixel a little later than it needs to.
    pub low_discrepancy: bool,
    /// Distinguishes two otherwise identical renders of the same scene.
    ///
    /// Feeds the initial `restart_index`, which is mixed into every pixel's
    /// sampler seed. Equal seeds give bit-identical images; different seeds
    /// give the same image with independent noise.
    ///
    /// Give a reference render a different seed: sharing one means sharing the
    /// sample stream -- with `low_discrepancy` on, an 8-sample render is
    /// literally a sub-net of a 4000-sample reference -- so the error between
    /// them is correlated and biased low.
    ///
    /// Updating a running render to a new seed renders what building one with
    /// that seed would.
    pub seed: u32,
    /// Whether the post-processors that declare themselves preview processors
    /// run on every batch, or only on the last one.
    ///
    /// Off, the default: the chain runs once, on the final batch. The buffer
    /// published on [`RenderProgress`] still follows the accumulation, it is
    /// just raw until the end.
    ///
    /// **Turn this on for an interactive viewport**, which is the case it
    /// exists for: a camera drag restarts the accumulation every frame and so
    /// never reaches a last batch. A drag frame on `create_test_scene` at
    /// 800x600 goes from 2.7 ms to 4.8 ms and stops being a one-sample image;
    /// see `interactive_restart_frame_cost` in `tests/interactive_test.rs`.
    ///
    /// Default off because the cost is charged per batch whether or not anyone
    /// is looking: the denoiser measures 1.8 ms of GPU time per batch at
    /// 800x600 against the 12 ms a batch is sized to fill, and a batch render
    /// reads only the last one.
    ///
    /// Which processors those are is [`crate::post::PostProcessor::preview`]:
    /// the denoiser and the saturation grade, not bloom. Nothing about the
    /// final image depends on this, since the chain always runs on a fresh copy
    /// of the accumulator.
    pub preview: bool,
}

impl Default for RenderConfig {
    fn default() -> Self {
        RenderConfig {
            width: 300,
            height: 200,
            samples_per_pixel: 50,
            max_depth: 10,
            samples_per_batch: 4,
            min_samples_per_pixel: 32,
            variance_threshold: 0.01,
            low_discrepancy: true,
            seed: 0,
            preview: false,
        }
    }
}

/// Contains all information needed to render an image
pub struct Scene {
    /// World is the hittable objects in the scene
    pub world: Hittables,
    /// A camera for defining the view of the world
    pub camera: CameraConfig,
    /// Background color of the scene
    pub background_color: Vec3,
    /// Render configuration
    pub render_config: RenderConfig,
    /// Post processors to apply to the rendered image, in order.
    ///
    /// Beside [`RenderConfig`] rather than in it: a processor's parameters are
    /// baked into its pipelines when it is built, so a chain cannot be compared,
    /// only replaced, and a new sample count should not have to replace it.
    pub post_processors: Vec<PostProcessors>,
}

/// A change to the scene a render is running on, sent to it while it runs.
///
/// Every part left `None` stays as it is. Parts are applied together, at the
/// next batch boundary, each for what it costs to change:
///
/// | outcome | parts |
/// |---|---|
/// | nothing | `samples_per_batch`, `preview` |
/// | the accumulation continues | `samples_per_pixel` raised, `min_samples_per_pixel`, `variance_threshold` |
/// | the finished image is republished through the full chain | `samples_per_pixel` lowered to what is already done, `post_processors` |
/// | the accumulation restarts | `camera`, `background_color`, `max_depth`, `low_discrepancy`, `seed`, `width`, `height`, `world` |
///
/// A new chain that reads the denoiser's guide restarts too, since the guide
/// is only traced on a restart.
///
/// A `world` is uploaded for what changed in it rather than whole: a subtree
/// [`Bvh`](crate::hittable::Bvh) the render already has costs nothing, and one
/// made by [`Bvh::transformed`](crate::hittable::Bvh::transformed) from it is
/// written over it in place. The primitives outside every subtree are laid out
/// again on every world update.
///
/// A world that leaves the scene with no light and a black background renders
/// black, rather than ending the render as [`Renderer::new`] would refuse it:
/// an editor passes through that state every time its last light is deleted.
///
/// ```
/// # use solstrale::camera::CameraConfig;
/// # use solstrale::geo::vec3::Vec3;
/// # use solstrale::renderer::SceneUpdate;
/// let camera_only: SceneUpdate = CameraConfig::default().into();
///
/// let mut background = SceneUpdate::default();
/// background.background_color = Some(Vec3::new(0.1, 0.1, 0.1));
/// ```
#[derive(Default)]
#[non_exhaustive]
pub struct SceneUpdate {
    /// A new camera.
    pub camera: Option<CameraConfig>,
    /// A new background colour.
    pub background_color: Option<Vec3>,
    /// A new render configuration, compared field by field against the one
    /// the render has.
    pub render_config: Option<RenderConfig>,
    /// A new post-processing chain.
    pub post_processors: Option<Vec<PostProcessors>>,
    /// A new world.
    pub world: Option<Hittables>,
}

impl SceneUpdate {
    /// Folds a later update into this one, the later one winning wherever both
    /// set a part.
    pub fn merge(&mut self, later: SceneUpdate) {
        fn take<T>(into: &mut Option<T>, later: Option<T>) {
            if later.is_some() {
                *into = later;
            }
        }
        take(&mut self.camera, later.camera);
        take(&mut self.background_color, later.background_color);
        take(&mut self.render_config, later.render_config);
        take(&mut self.post_processors, later.post_processors);
        take(&mut self.world, later.world);
    }
}

impl From<CameraConfig> for SceneUpdate {
    fn from(camera: CameraConfig) -> Self {
        SceneUpdate {
            camera: Some(camera),
            ..Default::default()
        }
    }
}

impl From<Scene> for SceneUpdate {
    fn from(scene: Scene) -> Self {
        SceneUpdate {
            camera: Some(scene.camera),
            background_color: Some(scene.background_color),
            render_config: Some(scene.render_config),
            post_processors: Some(scene.post_processors),
            world: Some(scene.world),
        }
    }
}

/// Progress reported back to the caller of the raytrace function
pub struct RenderProgress {
    /// progress is reported between 0 -> 1 and represents a percentage of completion
    pub progress: f64,
    /// Current speed of rendering in number of frames per second
    pub fps: Option<f64>,
    /// Estimated time left until rendering is complete
    pub estimated_time_left: Duration,
    /// Output buffer containing the image data, `width * height` pixels of
    /// `vec4<f32>`.
    ///
    /// The same buffer from one progress report to the next, so a caller
    /// caching a bind group per buffer handle rarely rebuilds it -- but not for
    /// the life of the render: a new size, a chain that becomes empty or
    /// stops being so, or a batch traced in bands after the chain became
    /// empty, publishes a different buffer.
    pub output_buffer: wgpu::Buffer,
    /// Width of the image in `output_buffer`, which is what a caller should
    /// take its stride from rather than from what it asked for.
    pub width: u32,
    /// Height of the image in `output_buffer`.
    pub height: u32,
}

/// Wall clock budget for the *work* a single dispatch adds, roughly one vsync
/// interval: an interactive caller shares its device and queue with us, so a
/// dispatch that overruns a display frame is a dropped frame for it.
///
/// Budgets the sample-proportional part of a dispatch only -- see
/// [`DispatchCost`] for why the fixed part is left out.
const TARGET_DISPATCH: Duration = Duration::from_millis(12);

/// Ceiling on the adaptive batch size, so a very cheap scene does not end up
/// reporting progress once a second.
const MAX_BATCH: u32 = 64;

/// Bands each sample of a render's first batch is traced in, before anything
/// is known about what one costs. Few enough to cost little on a cheap scene,
/// many enough that a sample of a large mesh does not stall the caller long.
const START_BANDS: u32 = 16;

/// Ceiling on the bands a sample is split into. Each costs a submission and a
/// wait, and the budget is met long before this on any scene worth tracing.
const MAX_BANDS: u32 = 64;

/// What one dispatch traces: `batch` samples of one of `bands` bands of the
/// image. A sample that costs more than [`TARGET_DISPATCH`] is split, so a
/// caller sharing the queue gets its frames in between the bands.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Step {
    batch: u32,
    bands: u32,
}

impl Step {
    /// Samples of the whole image in one dispatch
    fn work(&self) -> f64 {
        self.batch as f64 / self.bands as f64
    }

    fn for_work(work: f64) -> Step {
        if work >= 1. {
            Step {
                batch: (work as u32).min(MAX_BATCH),
                bands: 1,
            }
        } else {
            Step {
                batch: 1,
                bands: ((1. / work.max(f64::MIN_POSITIVE)).ceil() as u32).clamp(1, MAX_BANDS),
            }
        }
    }

    /// What a restart starts with: a single sample, to get an image of the new
    /// view out fast, still in as many bands as one takes.
    fn restarted(self) -> Step {
        Step { batch: 1, ..self }
    }

    /// What a render starts with: the configured batch, in bands that each
    /// trace a sixteenth of a sample
    fn start(batch: u32) -> Step {
        let batch = batch.max(1);
        Step {
            batch,
            bands: (batch * START_BANDS).min(MAX_BANDS),
        }
    }
}

/// What a dispatch costs in wall clock time: a fixed per-dispatch term plus a
/// per-sample one.
///
/// Both terms are needed, because the fixed one is not ours. An interactive
/// caller shares its queue with a vsync-throttled presenter, so our submission
/// is regularly serialised behind a swapchain acquire and a dispatch takes a
/// display frame longer than the work in it -- measured at 1384x784 on a 60 Hz
/// display, one batch of 8 samples costs 22.4 ms against a marginal 2.5 ms per
/// sample.
///
/// A single milliseconds-per-sample figure charges that latency to the samples,
/// and every batch size is then its own fixed point: at a batch of one the
/// measurement above reads 8.3 ms per sample, which asks for a batch of one,
/// and shrinking the batch cannot make the dispatch shorter, so nothing
/// contradicts the estimate. The render then runs at a third of the throughput
/// the same machine reaches from a higher fixed point.
///
/// Fitting the two terms apart keeps the budget on the work a dispatch adds
/// rather than on the latency it merely waits through.
#[derive(Debug)]
struct DispatchCost {
    /// Recent `(batch, milliseconds)` observations, oldest first.
    history: VecDeque<(f64, f64)>,
    /// Fixed part of a dispatch, in milliseconds.
    overhead: f64,
    /// Marginal cost of one sample, in milliseconds. What the batch size is
    /// tuned against.
    slope: f64,
    /// Moving average of a whole dispatch divided by its batch size: what a
    /// sample costs the caller once the fixed part is shared out over the
    /// batch. Reported and used for the time estimate, never for tuning.
    per_sample: Option<f64>,
}

/// How many observations the fit sees. Long enough to average out a queue that
/// hands us a display frame on one dispatch and not the next, short enough to
/// follow a scene whose cost falls as adaptive sampling retires pixels.
const COST_HISTORY: usize = 16;

/// Spread in batch size, as a variance, below which the two terms cannot be
/// told apart and the fit is not attempted.
const MIN_BATCH_VARIANCE: f64 = 0.2;

/// The same relative to the mean batch size squared, which is what decides
/// for the small batches and the fractions of a sample that bands trace. A
/// window with one batch half the size of the rest passes it.
const MIN_RELATIVE_BATCH_VARIANCE: f64 = 0.01;

/// Floor under a per-sample estimate. Only guards the divisions; a slope this
/// small already asks for [`MAX_BATCH`].
const MIN_SLOPE: f64 = 1e-3;

impl DispatchCost {
    fn new() -> Self {
        DispatchCost {
            history: VecDeque::with_capacity(COST_HISTORY),
            overhead: 0.,
            slope: MIN_SLOPE,
            per_sample: None,
        }
    }

    /// Folds in one completed dispatch that traced `batch` samples of the
    /// whole image, a fraction of one for a band.
    fn record(&mut self, batch: f64, elapsed: Duration) {
        let ms = elapsed.as_secs_f64() * 1000.;

        let per_sample = ms / batch;
        self.per_sample = Some(
            self.per_sample
                .map_or(per_sample, |prev| prev * 0.8 + per_sample * 0.2),
        );

        if self.history.len() == COST_HISTORY {
            self.history.pop_front();
        }
        self.history.push_back((batch, ms));

        if self.history.len() == 1 {
            // Nothing to fit a line through yet. Start by charging the whole
            // dispatch to the samples and let the first batch change separate
            // the terms.
            self.slope = per_sample.max(MIN_SLOPE);
            return;
        }

        self.fit();
    }

    /// Spread in the batch sizes the window was measured at.
    fn batch_variance(&self) -> f64 {
        let n = self.history.len() as f64;
        let mean = self.history.iter().map(|(b, _)| b).sum::<f64>() / n;
        self.history
            .iter()
            .map(|(b, _)| (b - mean).powi(2))
            .sum::<f64>()
            / n
    }

    /// Whether the batch sizes in the window are too alike to tell the two
    /// terms apart
    fn too_alike(&self) -> bool {
        let n = self.history.len() as f64;
        let mean = self.history.iter().map(|(b, _)| b).sum::<f64>() / n;
        self.batch_variance() < MIN_BATCH_VARIANCE.min(MIN_RELATIVE_BATCH_VARIANCE * mean * mean)
    }

    /// Least squares over [`Self::history`], falling back to correcting the
    /// slope alone while the batch size sits still.
    fn fit(&mut self) {
        let n = self.history.len() as f64;
        let mean_batch = self.history.iter().map(|(b, _)| b).sum::<f64>() / n;
        let mean_ms = self.history.iter().map(|(_, ms)| ms).sum::<f64>() / n;
        let variance = self.batch_variance();

        if self.too_alike() {
            // One batch size tells us what a dispatch costs there and nothing
            // about how that splits. Charge the drift to the samples and leave
            // the fixed part where the last fit put it, so the estimate at
            // least follows a scene whose cost is moving.
            let residual = mean_ms - (self.overhead + self.slope * mean_batch);
            self.slope = (self.slope + residual / mean_batch).max(MIN_SLOPE);
            return;
        }

        let covariance = self
            .history
            .iter()
            .map(|(b, ms)| (b - mean_batch) * (ms - mean_ms))
            .sum::<f64>()
            / n;

        // A non-positive slope means the dispatch time did not follow the batch
        // size at all over the window: the whole cost is latency, and the batch
        // wants to be as large as the caller tolerates.
        self.slope = (covariance / variance).max(MIN_SLOPE);
        self.overhead = (mean_ms - self.slope * mean_batch).max(0.);
    }

    /// Whether the batch size has to be moved before the fit can say anything.
    ///
    /// A window measured at a single batch size cannot separate the two terms,
    /// and the fallback in [`Self::fit`] then reproduces whatever estimate
    /// pinned the batch size there, right or wrong. Nothing else in the loop
    /// moves the batch size, so the model has to ask.
    fn needs_probe(&self) -> bool {
        self.history.len() == COST_HISTORY && self.too_alike()
    }

    /// What to go on with once the first batch has been measured: what fills
    /// the budget, up to `batch`. Not grown into by doubling, since the first
    /// batch was split to be measured rather than for what it costs.
    fn first_step(&self, batch: u32) -> Step {
        let target_ms = TARGET_DISPATCH.as_secs_f64() * 1000.;
        Step::for_work((target_ms / self.slope).min(batch.max(1) as f64))
    }

    /// Step whose samples fill [`TARGET_DISPATCH`], given the one before it.
    /// Grows by at most double, so a single anomalously cheap dispatch cannot
    /// blow it up and stall the next frame.
    fn next_step(&self, current: Step) -> Step {
        let target_ms = TARGET_DISPATCH.as_secs_f64() * 1000.;
        let work = current.work();
        let next = if self.needs_probe() {
            // Step away from a size that has told us all it can, so the next
            // fit has two of them to compare. Downwards at the ceiling, and
            // from a sample or less, where doubling would overrun the budget.
            if current.batch >= MAX_BATCH || work <= 1. {
                work / 2.
            } else {
                work * 2.
            }
        } else {
            (target_ms / self.slope).min(work * 2.)
        };
        Step::for_work(next)
    }

    /// Milliseconds a sample costs the caller, fixed part included. `None`
    /// until a dispatch has completed.
    fn ms_per_sample(&self) -> Option<f64> {
        self.per_sample
    }
}

/// Length of a single wait slice.
///
/// Waits are sliced rather than indefinite so that `abort` is still observed
/// while a dispatch is in flight, and so a wedged submission cannot hang the
/// render thread forever. Doubles as the idle poll interval.
const POLL_SLICE: Duration = Duration::from_millis(50);

/// Blocks until `index` has finished executing on the GPU.
///
/// Returns `Ok(false)` if an abort arrived while waiting.
///
/// Note this is a native-only guarantee: on WebGPU `PollType::Wait` is a no-op
/// and callbacks are driven by the window event loop instead.
fn wait_for_submission(
    device: &wgpu::Device,
    index: &wgpu::SubmissionIndex,
    abort: &Receiver<bool>,
) -> Result<bool, Box<dyn Error>> {
    loop {
        match device.poll(wgpu::PollType::Wait {
            submission_index: Some(index.clone()),
            timeout: Some(POLL_SLICE),
        }) {
            Ok(_) => return Ok(true),
            Err(wgpu::PollError::Timeout) => {
                if abort.try_recv().is_ok() {
                    return Ok(false);
                }
                // Still running. Recording the next dispatch here would defeat
                // the point of waiting, so go around again.
            }
            Err(e) => {
                return Err(SimpleError::new(format!("Failed to poll device: {}", e)).into());
            }
        }
    }
}

/// Pipelines a renderer keeps compiled, keyed on their full override set. A
/// drag that toggles a light on and off, or a resize back and forth, then
/// compiles each set once.
const PIPELINE_CACHE: usize = 16;

/// What applying a [`SceneUpdate`] asks of the render loop.
#[derive(Default)]
struct Outcome {
    /// The accumulation starts again from nothing.
    restart: bool,
    /// What a dispatch costs has changed enough that the model should start
    /// again too. Not on a camera or background change, which the model
    /// deliberately survives: it is dominated by the scene, not the view.
    reset_cost: bool,
    /// The chain runs once on the accumulator as it is, if it is finished.
    republish: bool,
}

/// Renderer is a central part of the raytracer responsible for controlling the
/// process reporting back progress to the caller
///
/// Nothing of the CPU scene is kept: holding it would keep the scene graph and
/// every decoded texture resident for the life of the render. What a
/// [`SceneUpdate`] needs to recognise an unchanged subtree is held weakly.
pub struct Renderer<'a> {
    config: RenderConfig,
    camera: CameraConfig,
    width: u32,
    height: u32,
    estimator: Estimator,
    /// What the tracer is compiled against instead of what the world says;
    /// only `specialisation_test` sets it.
    forced_specialisation: Option<Specialisation>,
    module: wgpu::ShaderModule,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    pipeline_key: Vec<(&'static str, u64)>,
    pipelines: HashMap<Vec<(&'static str, u64)>, wgpu::ComputePipeline>,
    world: GpuWorld,
    sampler: wgpu::Sampler,
    output_buffer: wgpu::Buffer,
    sample_count_buffer: wgpu::Buffer,
    gbuffer: wgpu::Buffer,
    /// Scratch copy the post-processing chain runs on, so the accumulator is
    /// never written by a post-processor. `None` when there is no chain and
    /// nothing has been traced in bands.
    post_buffer: Option<wgpu::Buffer>,
    bind_group: wgpu::BindGroup,
    camera_buffer: wgpu::Buffer,
    config_buffer: wgpu::Buffer,
    post_processors: Vec<PostProcessors>,
    render_config: GpuRenderConfig,
    /// Per-pass GPU timing. `None` unless `SOLSTRALE_GPU_TIMING` is set and the
    /// device supports timestamp queries, so the ordinary render allocates and
    /// encodes nothing for it -- see [`GpuTimer`].
    ///
    /// Deliberately not on [`RenderProgress`]: filling it would oblige a map
    /// and a poll every batch for a number no library consumer asked for.
    timer: Option<GpuTimer>,
    /// Times the whole chain has run, for the tests that say how often it must.
    #[cfg(test)]
    chain_runs: u32,
    /// Traces every sample in this many bands, whatever it costs
    #[cfg(test)]
    forced_bands: Option<u32>,
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
}

impl<'a> Renderer<'a> {
    /// Creates a new GPU renderer given a scene
    pub fn new(
        scene: Scene,
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
    ) -> Result<Self, Box<dyn Error>> {
        Self::build(scene, device, queue, None, SHIPPED_ESTIMATOR)
    }

    /// As [`Renderer::new`], but compiled as a reference estimator: next-event
    /// estimation off, so every emitter a BSDF path lands on is taken at full
    /// weight, and the firefly clamp lifted.
    ///
    /// The same integral as [`Renderer::new`] by a route that shares none of
    /// its light PDFs, MIS weights or bias. Converged, the two have to agree --
    /// the only check the suite has on those PDFs that does not go through the
    /// PDFs it is checking, which is why this is public at all.
    ///
    /// Far noisier per sample on a scene lit by discrete lights. For converged
    /// comparisons, not for rendering.
    pub fn bsdf_only_reference(
        scene: Scene,
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
    ) -> Result<Self, Box<dyn Error>> {
        let estimator = Estimator {
            nee_enabled: false,
            // Finite rather than infinite: an override reaches the shader as a
            // literal, and `min(x, inf)` is a NaN waiting for a backend that
            // folds it differently. Nothing a path can carry comes near this.
            clamping_threshold: f32::MAX,
        };
        Self::build(scene, device, queue, None, estimator)
    }

    /// As [`Renderer::new`], but able to compile the tracer against something
    /// other than what the scene says. `None` -- what every caller but
    /// `specialisation_test` passes -- derives it from the scene; see
    /// [`Specialisation`].
    #[cfg(test)]
    fn with_specialisation(
        scene: Scene,
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
        specialisation: Option<Specialisation>,
    ) -> Result<Self, Box<dyn Error>> {
        Self::build(scene, device, queue, specialisation, SHIPPED_ESTIMATOR)
    }

    /// The one constructor. Everything above it differs only in what the
    /// tracer is compiled as.
    fn build(
        scene: Scene,
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
        forced_specialisation: Option<Specialisation>,
        estimator: Estimator,
    ) -> Result<Self, Box<dyn Error>> {
        // A scene lit only by its background is fine -- a furnace test is made
        // of one, and NEE simply has nothing to sample there. What is rejected
        // is a scene with no light of either kind, which can only render black.
        // Only here: an update to such a scene renders it black instead.
        if !scene.world.has_lights() && scene.background_color.near_zero() {
            return Err(Box::new(SimpleError::new(
                "Scene should have at least one light or a non-black background",
            )));
        }

        let Scene {
            world,
            camera,
            background_color,
            render_config: config,
            post_processors,
        } = scene;
        let width = config.width as u32;
        let height = config.height as u32;

        let module =
            shader_module_with_luminance(device, "ray_trace.wgsl", include_str!("ray_trace.wgsl"));

        let world_buffers = GpuWorld::new(device, queue, &world);
        drop_elsewhere(world);

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let camera_buffer = create_and_upload_buffer(
            device,
            queue,
            "Camera Buffer",
            &[camera_to_gpu(&Camera::new(
                width as usize,
                height as usize,
                &camera,
            ))],
            BufferUsages::UNIFORM | BufferUsages::COPY_SRC,
        );

        let render_config = GpuRenderConfig {
            sample_count: 0,
            max_depth: config.max_depth.max(1),
            samples_per_batch: config.samples_per_batch.max(1),
            min_samples_per_pixel: config.min_samples_per_pixel,
            background_color: [
                background_color.x as f32,
                background_color.y as f32,
                background_color.z as f32,
            ],
            variance_threshold: config.variance_threshold,
            restart_index: config.seed,
            light_count: world_buffers.light_count,
            band: 0,
            bands: 1,
        };
        let config_buffer = create_and_upload_buffer(
            device,
            queue,
            "Config Buffer",
            &[render_config],
            BufferUsages::UNIFORM,
        );

        let bind_group_layout = bind_group_layout(
            device,
            &[
                storage_binding(false, 0), // 0: output buffer
                storage_binding(true, 0),  // 1: nodes
                storage_binding(true, 0),  // 2: spheres
                storage_binding(true, 0),  // 3: triangles
                storage_binding(true, 0),  // 4: quads
                storage_binding(true, 0),  // 5: materials
                uniform_binding(std::mem::size_of::<GpuCamera>() as u64), // 6: camera
                uniform_binding(std::mem::size_of::<GpuRenderConfig>() as u64), // 7: config
                texture_binding(wgpu::TextureViewDimension::D2), // 8: texture array
                sampler_binding(),         // 9: sampler
                storage_binding(true, 0),  // 10: lights
                storage_binding(true, 0),  // 11: primitive references
                storage_binding(true, 0),  // 12: triangle attributes
                storage_binding(true, 0),  // 13: quad attributes
                storage_binding(false, 0), // 14: per-pixel sample count
                storage_binding(false, 0), // 15: guide (denoiser G-buffer)
                storage_binding(true, 0),  // 16: dielectric energy tables
            ],
        );

        let (output_buffer, sample_count_buffer, gbuffer) = pixel_buffers(device, width, height);

        let specialisation = forced_specialisation.unwrap_or_else(|| {
            Specialisation::from_features(world_buffers.features, world_buffers.light_count)
        });
        // Only a denoising post-processor opens the G-buffer; see `writes_guide`.
        let writes_guide = post_processors.iter().any(|p| p.needs_guide());
        let constants = specialisation.constants(
            width,
            height,
            config.low_discrepancy,
            estimator,
            writes_guide,
        );
        let pipeline = compute_pipeline(device, &bind_group_layout, &module, &constants);
        let pipeline_key = key_of(&constants);

        let bind_group = bind_group(
            device,
            &bind_group_layout,
            &bindings(
                &world_buffers,
                &sampler,
                &output_buffer,
                &sample_count_buffer,
                &gbuffer,
                &camera_buffer,
                &config_buffer,
            ),
        );

        let mut renderer = Renderer {
            config,
            camera,
            width,
            height,
            estimator,
            forced_specialisation,
            module,
            bind_group_layout,
            pipelines: HashMap::from([(pipeline_key.clone(), pipeline.clone())]),
            pipeline,
            pipeline_key,
            world: world_buffers,
            sampler,
            output_buffer,
            sample_count_buffer,
            gbuffer,
            post_buffer: None,
            bind_group,
            camera_buffer,
            config_buffer,
            post_processors: Vec::new(),
            render_config,
            timer: GpuTimer::new(device, queue),
            #[cfg(test)]
            chain_runs: 0,
            #[cfg(test)]
            forced_bands: None,
            device,
            queue,
        };
        renderer.set_post_processors(post_processors);
        // Everything above was written through the queue, which wgpu stages
        // until the next submit and keeps pinned until then: a sponza-sized
        // scene is ~270 MB of VRAM and ~200 MB of staging. A renderer dropped
        // without rendering would otherwise hold it until someone else
        // submits, and a loop of them runs a shared GPU out of memory -- the
        // compositor's included.
        submit_gate::submit(queue, []);
        Ok(renderer)
    }

    /// Updates the camera buffer with a new camera configuration
    pub fn update_camera(&mut self, camera_config: &CameraConfig) {
        self.camera = *camera_config;
        self.write_camera();
    }

    fn write_camera(&self) {
        let camera_inst = Camera::new(self.width as usize, self.height as usize, &self.camera);
        let gpu_camera = camera_to_gpu(&camera_inst);
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::cast_slice(&[gpu_camera]));
    }

    /// Only a denoising post-processor opens the G-buffer, and filling it is
    /// an extra ray per pixel per accumulation run. Asked of the chain rather
    /// than inferred from it, so a post-processor added later cannot silently
    /// get zeroes.
    fn writes_guide(&self) -> bool {
        self.post_processors.iter().any(|p| p.needs_guide())
    }

    /// Takes the pipeline for the current world, size and chain, compiling it
    /// only if no earlier one was compiled for the same override set. Returns
    /// whether it changed.
    fn select_pipeline(&mut self) -> bool {
        let specialisation = self.forced_specialisation.unwrap_or_else(|| {
            Specialisation::from_features(self.world.features, self.world.light_count)
        });
        // Everything the tracer is specialised on. See [`Specialisation`] for
        // why these are overrides and not uniforms, and `ray_trace.wgsl` for
        // what each one strips.
        let constants = specialisation.constants(
            self.width,
            self.height,
            self.config.low_discrepancy,
            self.estimator,
            self.writes_guide(),
        );
        let key = key_of(&constants);
        if key == self.pipeline_key {
            return false;
        }

        let pipeline = match self.pipelines.get(&key) {
            Some(p) => p.clone(),
            None => {
                let p = compute_pipeline(
                    self.device,
                    &self.bind_group_layout,
                    &self.module,
                    &constants,
                );
                if self.pipelines.len() >= PIPELINE_CACHE {
                    let current = &self.pipeline_key;
                    let evict = self.pipelines.keys().find(|k| *k != current).cloned();
                    if let Some(evict) = evict {
                        self.pipelines.remove(&evict);
                    }
                }
                self.pipelines.insert(key.clone(), p.clone());
                p
            }
        };
        self.pipeline = pipeline;
        self.pipeline_key = key;
        true
    }

    fn rebuild_bind_group(&mut self) {
        self.bind_group = bind_group(
            self.device,
            &self.bind_group_layout,
            &bindings(
                &self.world,
                &self.sampler,
                &self.output_buffer,
                &self.sample_count_buffer,
                &self.gbuffer,
                &self.camera_buffer,
                &self.config_buffer,
            ),
        );
    }

    /// Replaces the chain, initialised at the current size, and keeps the
    /// scratch buffer it runs on in step with whether there is one.
    fn set_post_processors(&mut self, mut chain: Vec<PostProcessors>) {
        for p in &mut chain {
            p.initialize(self.device, self.queue, self.width, self.height);
        }
        self.post_processors = chain;
        // The post-processing chain runs on a copy, never on the accumulator:
        // writing into output_buffer would feed a processor's own output back
        // into the next batch's Welford merge. Only allocated when there is a
        // chain to run.
        if self.post_processors.is_empty() {
            self.post_buffer = None;
        } else if self.post_buffer.is_none() {
            self.post_buffer = Some(post_buffer(self.device, self.width, self.height));
        }
    }

    /// Applies an update, in dependency order: the size first, then the
    /// camera, whose projection needs the aspect ratio.
    fn apply(&mut self, update: SceneUpdate, completed: u32) -> Outcome {
        let mut outcome = Outcome::default();
        let mut camera_dirty = false;
        let mut rebind = false;
        let mut pipeline_dirty = false;
        let mut seeded = false;

        if let Some(config) = update.render_config {
            let old = std::mem::replace(&mut self.config, config);
            let new = &self.config;
            if (new.width, new.height) != (old.width, old.height) {
                self.width = new.width as u32;
                self.height = new.height as u32;
                (self.output_buffer, self.sample_count_buffer, self.gbuffer) =
                    pixel_buffers(self.device, self.width, self.height);
                if self.post_buffer.is_some() {
                    self.post_buffer = Some(post_buffer(self.device, self.width, self.height));
                }
                // Width and height are override constants of every
                // post-processor's pipelines too.
                for p in &mut self.post_processors {
                    p.initialize(self.device, self.queue, self.width, self.height);
                }
                camera_dirty = true;
                rebind = true;
                pipeline_dirty = true;
                outcome.restart = true;
                outcome.reset_cost = true;
            }
            if new.max_depth != old.max_depth {
                self.render_config.max_depth = new.max_depth.max(1);
                outcome.restart = true;
                outcome.reset_cost = true;
            }
            if new.low_discrepancy != old.low_discrepancy {
                pipeline_dirty = true;
                outcome.restart = true;
            }
            if new.seed != old.seed {
                self.render_config.restart_index = new.seed;
                seeded = true;
                outcome.restart = true;
            }
            // The Welford state stays valid under both, and adaptive skipping
            // is decided again on every dispatch.
            self.render_config.min_samples_per_pixel = new.min_samples_per_pixel;
            self.render_config.variance_threshold = new.variance_threshold;
            // A render already past its new sample count would otherwise go
            // idle without ever running the last batch's chain.
            if new.samples_per_pixel < old.samples_per_pixel && new.samples_per_pixel <= completed {
                outcome.republish = true;
            }
        }

        if let Some(camera) = update.camera {
            self.camera = camera;
            camera_dirty = true;
            outcome.restart = true;
        }
        if camera_dirty {
            self.write_camera();
        }

        if let Some(background) = update.background_color {
            self.render_config.background_color = [
                background.x as f32,
                background.y as f32,
                background.z as f32,
            ];
            outcome.restart = true;
        }

        if let Some(chain) = update.post_processors {
            let guided = self.writes_guide();
            self.set_post_processors(chain);
            let guide = self.writes_guide();
            if guide != guided {
                pipeline_dirty = true;
            }
            // The guide is only traced on a restart.
            if guide && !guided {
                outcome.restart = true;
            }
            outcome.republish = true;
        }

        if let Some(world) = update.world {
            self.world.update(self.device, self.queue, &world);
            drop_elsewhere(world);
            self.render_config.light_count = self.world.light_count;
            rebind = true;
            pipeline_dirty = true;
            outcome.restart = true;
            outcome.reset_cost = true;
        }

        if pipeline_dirty && self.select_pipeline() {
            outcome.reset_cost = true;
        }
        if rebind {
            self.rebuild_bind_group();
        }
        if outcome.restart && !seeded {
            // Sample indices restart at zero too, so without a fresh
            // restart_index the RNG would hand every frame of a camera drag the
            // identical sample sequence.
            self.render_config.restart_index = self.render_config.restart_index.wrapping_add(1);
        }
        outcome
    }

    /// Records the chain onto `encoder`, on a fresh copy of the accumulator.
    /// `full` runs every processor, which is what the last batch does;
    /// otherwise only the preview ones run, and only with `preview` on.
    fn encode_chain(&mut self, encoder: &mut wgpu::CommandEncoder, completed: u32, full: bool) {
        let Some(post_buffer) = &self.post_buffer else {
            return;
        };
        // Refreshed every batch, not just the one the whole chain runs on: the
        // post buffer is what RenderProgress publishes, so a caller watching an
        // unfinished render has to see the accumulated image there. 0.05 ms of
        // a 10 ms dispatch at 800x600; see `post_copy`.
        let size = (self.width * self.height) as u64 * crate::post::PIXEL_SIZE;
        let src = &self.output_buffer;
        let copy = |encoder: &mut wgpu::CommandEncoder| {
            encoder.copy_buffer_to_buffer(src, 0, post_buffer, 0, size);
        };
        match self.timer.as_mut() {
            Some(timer) => timer.encoder_scope(encoder, "post_copy", copy),
            None => copy(encoder),
        }

        let mut ctx = crate::post::PostProcessContext {
            encoder,
            buffer: post_buffer,
            accumulator: &self.output_buffer,
            sample_count_buffer: &self.sample_count_buffer,
            gbuffer: &self.gbuffer,
            samples_completed: completed,
            device: self.device,
            timer: self.timer.as_mut(),
        };
        // On any batch but the last, only the processors that say they belong
        // in a preview. A drag never reaches a last batch: every frame of one
        // restarts the accumulation, so this is the only path on which a moving
        // camera is ever filtered at all.
        for p in &self.post_processors {
            if full || (self.config.preview && p.preview()) {
                // A processor's own encoding does not fail on anything but a
                // programming error, which is worth a panic in the loop.
                p.post_process(&mut ctx)
                    .expect("post-processor failed to encode");
            }
        }
        #[cfg(test)]
        if full {
            self.chain_runs += 1;
        }
    }

    fn progress(&self, completed: u32, ms_per_sample: f64) -> RenderProgress {
        let samples_per_pixel = self.config.samples_per_pixel;
        RenderProgress {
            progress: (completed as f64 / samples_per_pixel.max(1) as f64).min(1.),
            fps: Some(1000. / ms_per_sample.max(MIN_SLOPE)),
            estimated_time_left: calculate_estimated_time_left(
                ms_per_sample,
                samples_per_pixel.saturating_sub(completed),
            ),
            output_buffer: self
                .post_buffer
                .as_ref()
                .unwrap_or(&self.output_buffer)
                .clone(),
            width: self.width,
            height: self.height,
        }
    }

    /// Runs the whole chain on the accumulator as it stands and publishes the
    /// result: what a finished render owes a caller whose change left it with
    /// nothing more to trace.
    fn republish(
        &mut self,
        output: &Sender<RenderProgress>,
        completed: u32,
        cost: &DispatchCost,
    ) -> Result<(), Box<dyn Error>> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        self.encode_chain(&mut encoder, completed, true);
        if let Some(timer) = &self.timer {
            timer.resolve(&mut encoder);
        }
        submit_gate::submit(self.queue, [encoder.finish()]);
        if let Some(timer) = &mut self.timer {
            timer.take(self.device);
        }
        output.send(self.progress(completed, cost.ms_per_sample().unwrap_or(MIN_SLOPE)))?;
        Ok(())
    }

    /// Executes the rendering of the image on the GPU
    ///
    /// Takes [`SceneUpdate`]s from `updates` while it runs; see there for what
    /// each part costs. With `idle_after_rendering` a finished render waits for
    /// the next update rather than returning, and returns when `updates` is
    /// dropped.
    pub fn render(
        &mut self,
        output: &Sender<RenderProgress>,
        updates: &Receiver<SceneUpdate>,
        abort: &Receiver<bool>,
        idle_after_rendering: bool,
    ) -> Result<(), Box<dyn Error>> {
        // Number of samples already accumulated into the output buffer.
        let mut completed = 0;
        // A first batch in bands to measure what a sample costs, then the
        // configured batch size or less, continuously re-tuned to keep the
        // work in a single dispatch inside TARGET_DISPATCH.
        let start = Step::start(self.config.samples_per_batch);
        let mut step = start;
        // The step the batch being traced band by band was started with, and
        // its next band. Kept until the batch is done, so a new step cannot
        // leave rows out.
        let mut banded: Option<(Step, u32)> = None;
        // Work and wall clock time of the dispatches of the batch being
        // traced, and how many. Recorded as their mean once it is done, which
        // evens out bands that cost more than others for what they cover.
        let mut traced = (0., Duration::ZERO, 0);
        // Whether the first batch since the cost model was reset is done. It
        // only picks the step to go on with: a batch in bands costs another
        // amount per sample than what follows it, and the fit is better off
        // without it.
        let mut measured = false;
        // What a dispatch costs. Dominated by the scene rather than by the
        // view, so it deliberately survives camera changes and only has to
        // re-converge when the scene changes character.
        let mut cost = DispatchCost::new();
        // The first dispatch of a run pays for shader and allocation warm-up
        // that no later one does, and is left out of the cost model rather
        // than left to age out of it.
        let mut first_dispatch = true;
        // An update picked up while idling, handled at the top of the next
        // iteration together with any that arrived after it.
        let mut idle_update: Option<SceneUpdate> = None;

        loop {
            if abort.try_recv().is_ok() {
                return Ok(());
            }

            let mut update = idle_update.take();
            while let Ok(later) = updates.try_recv() {
                match &mut update {
                    Some(u) => u.merge(later),
                    None => update = Some(later),
                }
            }

            if let Some(update) = update {
                let outcome = self.apply(update, completed);
                if outcome.restart {
                    // Restart the accumulation. The output buffer is
                    // deliberately not cleared: the shader overwrites every
                    // pixel it covers when sample_count is zero, so clearing
                    // only costs a dispatch and leaves a window where a caller
                    // sees black.
                    completed = 0;
                    banded = None;
                    traced = (0., Duration::ZERO, 0);
                }
                if outcome.reset_cost {
                    cost = DispatchCost::new();
                    first_dispatch = true;
                    measured = false;
                    // A batch sized for the old scene can stall on the new
                    if banded.is_none() {
                        step = start;
                    }
                }
                if outcome.restart {
                    // Get an image of the new view out as fast as possible,
                    // then grow back into the budget. Carrying a large batch
                    // across the restart would spend a whole dispatch before
                    // showing anything of where the camera now points.
                    step = step.restarted();
                }
                if outcome.republish && completed > 0 && completed >= self.config.samples_per_pixel
                {
                    self.republish(output, completed, &cost)?;
                }
            }

            let samples_per_pixel = self.config.samples_per_pixel;
            if completed >= samples_per_pixel {
                if !idle_after_rendering {
                    break;
                }
                // Block on the channel rather than polling it, so a converged
                // image costs nothing and reacts the moment an update arrives.
                match updates.recv_timeout(POLL_SLICE) {
                    Ok(update) => idle_update = Some(update),
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => return Ok(()),
                }
                continue;
            }

            #[cfg(test)]
            if let Some(bands) = self.forced_bands {
                step = Step { batch: 1, bands };
            }
            let (dispatch_step, band) = banded.unwrap_or((step, 0));
            // Never overshoot the requested sample count.
            let batch = dispatch_step.batch.min(samples_per_pixel - completed);
            let stripes = self.height.div_ceil(8);
            let bands = dispatch_step.bands.min(stripes);
            // A caller repainting between bands must not see a batch half
            // traced, so a copy made once it is done is what gets published
            if bands > 1 && self.post_buffer.is_none() {
                self.post_buffer = Some(post_buffer(self.device, self.width, self.height));
            }
            let band_stripes = (stripes - band).div_ceil(bands);
            let batch_done = band + 1 >= bands;
            self.render_config.sample_count = completed;
            self.render_config.samples_per_batch = batch;
            self.render_config.band = band;
            self.render_config.bands = bands;
            self.queue.write_buffer(
                &self.config_buffer,
                0,
                bytemuck::cast_slice(&[self.render_config]),
            );

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

            add_compute_pass_2d(
                &mut encoder,
                &self.pipeline,
                &self.bind_group,
                self.width.div_ceil(8),
                band_stripes,
                self.timer.as_mut(),
                "trace",
            );

            let last_batch = completed + batch >= samples_per_pixel;
            if batch_done {
                self.encode_chain(&mut encoder, completed, last_batch);
            }

            // After the last timed pass and before `finish`, so the resolve
            // sees every timestamp this command buffer wrote.
            if let Some(timer) = &self.timer {
                timer.resolve(&mut encoder);
            }

            let command_buffer = encoder.finish();
            let dispatch_start = Instant::now();
            let submission = submit_gate::submit(self.queue, [command_buffer]);

            // Back-pressure. Queued submissions add directly to the frame
            // latency of a caller sharing the device, and without a wait this
            // loop runs thousands of iterations ahead of the GPU. Waiting also
            // makes the progress reported below describe completed work.
            if !wait_for_submission(self.device, &submission, abort)? {
                return Ok(());
            }
            let dispatch_time = dispatch_start.elapsed();

            if let Some(timer) = &mut self.timer {
                report_dispatch(batch, dispatch_time, &timer.take(self.device));
            }

            let work = batch as f64 * band_stripes as f64 / stripes as f64;
            if first_dispatch {
                first_dispatch = false;
            } else {
                traced = (traced.0 + work, traced.1 + dispatch_time, traced.2 + 1);
            }

            if !batch_done {
                banded = Some((dispatch_step, band + 1));
                continue;
            }
            banded = None;
            completed += batch;

            let (traced_work, traced_time, dispatches) = std::mem::take(&mut traced);
            if dispatches > 0 {
                let (work, time) = (traced_work / dispatches as f64, traced_time / dispatches);
                if measured {
                    cost.record(work, time);
                    step = cost.next_step(step);
                } else {
                    let mut first = DispatchCost::new();
                    first.record(work, time);
                    step = first.first_step(self.config.samples_per_batch);
                    measured = true;
                }
            }

            let ms_per_sample = cost.ms_per_sample().unwrap_or_else(|| {
                dispatch_time.as_secs_f64() * 1000. * dispatch_step.bands as f64 / batch as f64
            });

            output.send(self.progress(completed, ms_per_sample))?;
        }

        Ok(())
    }
}

/// Drops a world once it is uploaded, on another thread. Freeing a scene graph
/// is not free -- a 250k-triangle mesh the caller let go of is ~94 MB of
/// `Triangle` to walk, 9 ms of it -- and the next dispatch has no need to wait
/// for it.
fn drop_elsewhere(world: Hittables) {
    rayon::spawn(move || drop(world));
}

/// What a pipeline is cached under: its override constants, as bits.
fn key_of(constants: &[(&'static str, f64)]) -> Vec<(&'static str, u64)> {
    constants
        .iter()
        .map(|&(name, value)| (name, value.to_bits()))
        .collect()
}

/// The accumulator, the per-pixel sample count and the guide, for one size.
fn pixel_buffers(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer) {
    let pixels = (width * height) as u64;
    let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Output Buffer"),
        // vec3 is 16 bytes aligned (as vec4 effectively)
        size: pixels * 16,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    // Actual accumulated sample count per pixel, used by adaptive sampling
    // to skip converged pixels. Its initial contents are never read as-is:
    // the shader always resets a pixel's count when `sample_count == 0`.
    let sample_count_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Sample Count Buffer"),
        size: pixels * 4,
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });

    // Primary-hit albedo, normal and camera distance, packed 16 bytes per
    // pixel. Written by the tracer on the first dispatch of an accumulation
    // run and read only by a denoising post-processor. COPY_SRC so tests can
    // read it back.
    let gbuffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Guide Buffer"),
        size: pixels * 16,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    (output_buffer, sample_count_buffer, gbuffer)
}

fn post_buffer(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Post Process Buffer"),
        size: (width * height) as u64 * crate::post::PIXEL_SIZE,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// The tracer's bindings, in the order `bind_group_layout` declares them.
fn bindings<'b>(
    world: &'b GpuWorld,
    sampler: &'b wgpu::Sampler,
    output_buffer: &'b wgpu::Buffer,
    sample_count_buffer: &'b wgpu::Buffer,
    gbuffer: &'b wgpu::Buffer,
    camera_buffer: &'b wgpu::Buffer,
    config_buffer: &'b wgpu::Buffer,
) -> [wgpu::BindingResource<'b>; 17] {
    let buffer = |b: &'b wgpu::Buffer| wgpu::BindingResource::Buffer(b.as_entire_buffer_binding());
    [
        buffer(output_buffer),
        buffer(&world.nodes.buffer),
        buffer(&world.spheres.buffer),
        buffer(&world.triangle_pos.buffer),
        buffer(&world.quad_pos.buffer),
        buffer(&world.materials.buffer),
        buffer(camera_buffer),
        buffer(config_buffer),
        wgpu::BindingResource::TextureView(&world.atlas_view),
        wgpu::BindingResource::Sampler(sampler),
        buffer(&world.lights.buffer),
        buffer(&world.prim_refs.buffer),
        buffer(&world.triangle_attr.buffer),
        buffer(&world.quad_attr.buffer),
        buffer(sample_count_buffer),
        buffer(gbuffer),
        buffer(&world.dielectric_energy.buffer),
    ]
}

/// Time left, from the measured cost of a sample rather than from the elapsed
/// time of the run. Restarting the accumulation on a camera change therefore
/// does not throw the estimate off.
fn calculate_estimated_time_left(ms_per_sample: f64, samples_left: u32) -> Duration {
    Duration::from_secs_f64(ms_per_sample / 1000. * samples_left as f64)
}

fn camera_to_gpu(camera_inst: &Camera) -> GpuCamera {
    GpuCamera {
        origin: [
            camera_inst.origin.x as f32,
            camera_inst.origin.y as f32,
            camera_inst.origin.z as f32,
        ],
        lens_radius: camera_inst.lens_radius as f32,
        lower_left_corner: [
            camera_inst.lower_left_corner.x as f32,
            camera_inst.lower_left_corner.y as f32,
            camera_inst.lower_left_corner.z as f32,
        ],
        _pad1: 0.0,
        horizontal: [
            camera_inst.horizontal.x as f32,
            camera_inst.horizontal.y as f32,
            camera_inst.horizontal.z as f32,
        ],
        _pad2: 0.0,
        vertical: [
            camera_inst.vertical.x as f32,
            camera_inst.vertical.y as f32,
            camera_inst.vertical.z as f32,
        ],
        _pad3: 0.0,
        u: [
            camera_inst.u.x as f32,
            camera_inst.u.y as f32,
            camera_inst.u.z as f32,
        ],
        _pad4: 0.0,
        v: [
            camera_inst.v.x as f32,
            camera_inst.v.y as f32,
            camera_inst.v.z as f32,
        ],
        _pad5: 0.0,
    }
}

fn create_and_upload_buffer<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    data: &[T],
    usage: BufferUsages,
) -> wgpu::Buffer {
    let size_bytes = size_of_val(data) as u64;

    // Ensure the minimum size for a valid buffer and pad to 16 bytes for WGSL array compatibility
    let mut effective_size = if size_bytes == 0 {
        size_of::<T>() as u64
    } else {
        size_bytes
    };

    if effective_size % 16 != 0 {
        effective_size = ((effective_size / 16) + 1) * 16;
    }

    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: effective_size,
        usage: usage | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    if size_bytes > 0 {
        queue.write_buffer(&buffer, 0, bytemuck::cast_slice(data));
    }

    buffer
}

#[cfg(test)]
mod test {
    use crate::renderer::{
        DispatchCost, MAX_BATCH, Step, TARGET_DISPATCH, calculate_estimated_time_left,
    };
    use std::time::Duration;

    /// Runs the render loop's batch-size feedback against a cost function,
    /// returning the batch size used by each dispatch.
    ///
    /// `cost_ms` is given the dispatch index as well as the batch size, so a
    /// test can make the first dispatches cost what warm-up makes them cost.
    fn settle(cost_ms: impl Fn(u32, usize) -> f64, start_batch: u32) -> Vec<u32> {
        settle_steps(|s, d| cost_ms(s.batch, d), start_batch)
            .into_iter()
            .map(|s| s.batch)
            .collect()
    }

    /// As [`settle`], with a cost function of the whole step, bands included
    fn settle_steps(cost_ms: impl Fn(Step, usize) -> f64, start_batch: u32) -> Vec<Step> {
        let mut cost = DispatchCost::new();
        let mut step = Step {
            batch: start_batch,
            bands: 1,
        };
        let mut steps = Vec::new();

        for dispatch in 0..400 {
            steps.push(step);
            cost.record(
                step.work(),
                Duration::from_secs_f64(cost_ms(step, dispatch) / 1000.),
            );
            step = cost.next_step(step);
        }

        steps
    }

    /// Mean throughput in samples per millisecond once the feedback has
    /// settled, which is what the batch size is ultimately chosen for.
    fn settled_throughput(batches: &[u32], cost_ms: impl Fn(u32, usize) -> f64) -> f64 {
        let from = batches.len() / 2;
        let samples: u32 = batches[from..].iter().sum();
        let ms: f64 = batches[from..]
            .iter()
            .enumerate()
            .map(|(i, &b)| cost_ms(b, from + i))
            .sum();
        samples as f64 / ms
    }

    #[test]
    fn test_dispatch_cost_separates_the_fixed_term() {
        // Shaped like the measurement in DispatchCost's documentation: a
        // dispatch costs a display frame of queue latency plus real work.
        let batches = settle(|b, _| 16.7 + 2.5 * b as f64, 4);

        let target = TARGET_DISPATCH.as_secs_f64() * 1000. / 2.5;
        let settled = batches[batches.len() - 1];
        assert!(
            (settled as f64 - target).abs() <= 1.,
            "batch size {} should fill the budget with samples at 2.5 ms each, expected about {}",
            settled,
            target
        );
    }

    #[test]
    fn test_dispatch_cost_does_not_collapse_under_queue_latency() {
        // The measured curve at 1384x784 on a 60 Hz display, where charging
        // the latency to the samples pins the batch size at one.
        let cost_ms = |b: u32, _: usize| 6.0 + 2.5 * b as f64;
        let peak = 1. / 2.5;

        for start_batch in [1, 2, 4, 16, MAX_BATCH] {
            let batches = settle(cost_ms, start_batch);
            let throughput = settled_throughput(&batches, cost_ms);

            assert!(
                batches[batches.len() - 1] > 1,
                "batch size collapsed to one from a start of {}",
                start_batch
            );
            assert!(
                throughput > peak * 0.6,
                "throughput {:.3} from a start of {} is far below the {:.3} the cost function allows",
                throughput,
                start_batch,
                peak
            );
        }
    }

    #[test]
    fn test_dispatch_cost_recovers_from_a_warm_up_dispatch() {
        // The first dispatches pay for warm-up, and an estimate from those
        // alone asks for the smallest batch there is. The model has to keep
        // probing until the dispatch time contradicts it.
        let cost_ms = |b: u32, dispatch: usize| {
            if dispatch < 2 {
                200.
            } else {
                6.0 + 2.5 * b as f64
            }
        };
        let batches = settle(cost_ms, 4);
        let throughput = settled_throughput(&batches, cost_ms);

        assert!(
            throughput > (1. / 2.5) * 0.6,
            "throughput {:.3} never recovered from the warm-up dispatches",
            throughput
        );
    }

    #[test]
    fn test_dispatch_cost_splits_samples_that_overrun_the_budget() {
        // A sample costs ten times the budget, as a large mesh does: a sample
        // is split into bands that each fit, and probing never runs a
        // dispatch to a whole sample or more.
        let cost_ms = |s: Step, _: usize| 0.2 + 120. * s.work();
        let steps = settle_steps(cost_ms, 4);
        let settled = &steps[steps.len() / 2..];

        for s in settled {
            assert_eq!(1, s.batch);
            assert!(
                cost_ms(*s, 0) <= 2.5 * TARGET_DISPATCH.as_secs_f64() * 1000.,
                "a dispatch of {:?} costs {} ms",
                s,
                cost_ms(*s, 0)
            );
        }
        let within = settled
            .iter()
            .filter(|s| cost_ms(**s, 0) <= TARGET_DISPATCH.as_secs_f64() * 1000. * 1.1)
            .count();
        assert!(
            within * 4 > settled.len() * 3,
            "only {} of {} dispatches kept to the budget",
            within,
            settled.len()
        );
        // Probes split finer, which costs submissions but never a frame
        let fine = settled.iter().filter(|s| s.bands <= 20).count();
        assert!(
            fine * 4 > settled.len() * 3,
            "only {} of {} dispatches used 20 bands or fewer",
            fine,
            settled.len()
        );
    }

    #[test]
    fn test_dispatch_cost_splits_under_queue_latency() {
        // Each band waits through a display frame it does not cost, which
        // must not read as the sample getting dearer the more it is split.
        let cost_ms = |s: Step, _: usize| 16.7 + 120. * s.work();
        let steps = settle_steps(cost_ms, 1);
        let settled = &steps[steps.len() / 2..];
        let bands: Vec<u32> = settled.iter().map(|s| s.bands).collect();
        let fine = bands.iter().filter(|&&b| (10..=20).contains(&b)).count();
        assert!(fine * 4 > bands.len() * 3, "settled on {:?}", bands);
    }

    #[test]
    fn test_steps_for_work() {
        assert_eq!(Step { batch: 3, bands: 1 }, Step::for_work(3.7));
        assert_eq!(Step { batch: 1, bands: 4 }, Step::for_work(0.25));
        assert_eq!(
            Step {
                batch: MAX_BATCH,
                bands: 1
            },
            Step::for_work(1000.)
        );
        assert_eq!(
            Step {
                batch: 1,
                bands: 64
            },
            Step::for_work(0.)
        );
    }

    #[test]
    fn test_dispatch_cost_reports_what_a_sample_costs_the_caller() {
        let mut cost = DispatchCost::new();
        assert_eq!(cost.ms_per_sample(), None);

        // The fixed part is the caller's to wait through, so it belongs in the
        // reported rate even though the batch size is not tuned against it.
        for _ in 0..100 {
            cost.record(8., Duration::from_secs_f64((6.0 + 2.5 * 8.) / 1000.));
        }
        let per_sample = cost.ms_per_sample().unwrap();
        assert!(
            (per_sample - 26. / 8.).abs() < 0.01,
            "reported {} ms per sample, expected {}",
            per_sample,
            26. / 8.
        );
    }

    #[test]
    fn test_calculate_estimated_time_left() {
        let mut time_left = calculate_estimated_time_left(1000., 99);
        assert_eq!(time_left, Duration::from_secs(99));

        time_left = calculate_estimated_time_left(20., 50);
        assert_eq!(time_left, Duration::from_secs(1));

        time_left = calculate_estimated_time_left(20., 0);
        assert_eq!(time_left, Duration::from_secs(0));
    }

    #[test]
    fn test_update_camera() {
        use crate::camera::CameraConfig;
        use crate::geo::transformation::NopTransformer;
        use crate::geo::vec3::Vec3;
        use crate::hittable::{Bvh, Sphere};
        use crate::material::DiffuseLight;
        use crate::renderer::gpu_data::GpuCamera;
        use crate::renderer::{RenderConfig, Renderer, Scene};
        use crate::util::wgpu_util::{get_result_from_buffer, get_wgpu_device_and_queue};

        let (device, queue) = get_wgpu_device_and_queue();
        let render_config = RenderConfig {
            width: 10,
            height: 10,
            ..Default::default()
        };
        let mut world = Vec::new();
        world.push(
            Sphere::new(
                Vec3::new(0., 10., 0.),
                1.,
                DiffuseLight::new(1., 1., 1., None).into(),
                &NopTransformer(),
            )
            .into(),
        );

        let scene = Scene {
            world: Bvh::new(world).into(),
            camera: CameraConfig {
                look_from: Vec3::new(0., 0., 1.),
                ..Default::default()
            },
            background_color: Vec3::new(0., 0., 0.),
            render_config,
            post_processors: vec![],
        };

        let mut renderer = Renderer::new(scene, device, queue).unwrap();

        let new_config = CameraConfig {
            look_from: Vec3::new(0., 0., 10.),
            ..Default::default()
        };

        renderer.update_camera(&new_config);

        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: std::mem::size_of::<GpuCamera>() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(
            &renderer.camera_buffer,
            0,
            &staging_buffer,
            0,
            std::mem::size_of::<GpuCamera>() as u64,
        );
        queue.submit(Some(encoder.finish()));

        let camera_data: Vec<GpuCamera> = get_result_from_buffer(device, &staging_buffer);
        assert_eq!(camera_data[0].origin, [0., 0., 10.]);
    }

    /// Decodes an IEEE half. Only the cases octahedral coordinates actually
    /// produce are handled: zero and the normal range. Subnormals are below
    /// 6e-5 and read as zero, which is within this test's tolerances anyway.
    fn f16_to_f32(bits: u16) -> f32 {
        let sign = ((bits >> 15) & 1) as u32;
        let exp = ((bits >> 10) & 0x1f) as u32;
        let frac = (bits & 0x3ff) as u32;
        if exp == 0 {
            return f32::from_bits(sign << 31);
        }
        f32::from_bits((sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13))
    }

    /// A chain that reads the guide, which is what makes the tracer fill it.
    /// `writes_guide` is compiled from what the chain declares, so without one
    /// there is nothing to read back.
    fn guide_reader(device: &wgpu::Device) -> crate::post::PostProcessors {
        crate::post::DenoisePostProcessor::new(1., None, None, device)
            .unwrap()
            .into()
    }

    /// Inverse of `oct_encode` in ray_trace.wgsl. Must stay in step with it.
    fn oct_decode(e: [f32; 2]) -> [f32; 3] {
        let mut v = [e[0], e[1], 1.0 - e[0].abs() - e[1].abs()];
        if v[2] < 0.0 {
            let x = (1.0 - v[1].abs()) * if v[0] >= 0.0 { 1.0 } else { -1.0 };
            let y = (1.0 - v[0].abs()) * if v[1] >= 0.0 { 1.0 } else { -1.0 };
            v[0] = x;
            v[1] = y;
        }
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / len, v[1] / len, v[2] / len]
    }

    /// Pins all four packed slots against a scene whose answer is known
    /// analytically, which catches the two traps in the encoding: the
    /// octahedral round trip, and using `rec.t` (in units of the unnormalised
    /// primary ray) where a world-space distance is meant.
    #[test]
    fn test_gbuffer_direct_hit() {
        use crate::camera::CameraConfig;
        use crate::geo::transformation::NopTransformer;
        use crate::geo::vec3::Vec3;
        use crate::hittable::{Bvh, Hittables, Sphere};
        use crate::material::texture::SolidColor;
        use crate::material::{DiffuseLight, Lambertian};
        use crate::renderer::{RenderConfig, Renderer, Scene};
        use crate::util::wgpu_util::{get_result_from_buffer, get_wgpu_device_and_queue};
        use std::sync::mpsc::channel;

        let (device, queue) = get_wgpu_device_and_queue();

        // Odd dimensions so there is a true centre pixel, and no aperture so the
        // primary ray carries no lens jitter.
        const SIZE: u32 = 41;
        let render_config = RenderConfig {
            width: SIZE as usize,
            height: SIZE as usize,
            samples_per_pixel: 1,
            ..Default::default()
        };

        // A yellow sphere of radius 0.5 at the origin, seen from 4 units away:
        // the centre ray hits its near pole at z = 0.5, so the camera distance
        // is 3.5 and the surface normal there points straight back at the camera.
        let world: Vec<Hittables> = vec![
            Sphere::new(
                Vec3::new(0., 0., 0.),
                0.5,
                Lambertian::new(SolidColor::new(1., 1., 0.).into(), None).into(),
                &NopTransformer(),
            )
            .into(),
            // The renderer requires a light. Far outside the 20 degree frustum,
            // so it cannot be the primary hit for any pixel under test.
            Sphere::new(
                Vec3::new(0., 100., 0.),
                20.,
                DiffuseLight::new(10., 10., 10., None).into(),
                &NopTransformer(),
            )
            .into(),
        ];

        let scene = Scene {
            world: Bvh::new(world).into(),
            camera: CameraConfig {
                vertical_fov_degrees: 20.,
                aperture_size: 0.,
                look_from: Vec3::new(0., 0., 4.),
                look_at: Vec3::new(0., 0., 0.),
                up: Vec3::new(0., 1., 0.),
            },
            background_color: Vec3::new(0.2, 0.3, 0.5),
            render_config,
            // The tracer only fills the G-buffer when something in the chain
            // reads it, so a test that reads it has to ask for it the way a
            // caller would rather than through a back door.
            post_processors: vec![guide_reader(device)],
        };

        let mut renderer = Renderer::new(scene, device, queue).unwrap();
        let (output_sender, output_receiver) = channel();
        let (_update_sender, update_receiver) = channel();
        let (_abort_sender, abort_receiver) = channel();
        renderer
            .render(&output_sender, &update_receiver, &abort_receiver, false)
            .unwrap();
        drop(output_sender);
        for _ in output_receiver {}

        let size = (SIZE * SIZE * 16) as u64;
        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(&renderer.gbuffer, 0, &staging_buffer, 0, size);
        queue.submit(Some(encoder.finish()));
        let guide: Vec<[u32; 4]> = get_result_from_buffer(device, &staging_buffer);

        let centre = guide[((SIZE / 2) * SIZE + SIZE / 2) as usize];

        let albedo = [
            (centre[0] & 0xff) as f32 / 255.,
            ((centre[0] >> 8) & 0xff) as f32 / 255.,
            ((centre[0] >> 16) & 0xff) as f32 / 255.,
        ];
        assert!(
            albedo[0] > 0.99 && albedo[1] > 0.99 && albedo[2] < 0.01,
            "centre albedo should be the sphere's yellow, was {:?}",
            albedo
        );

        let normal = oct_decode([
            f16_to_f32((centre[1] & 0xffff) as u16),
            f16_to_f32((centre[1] >> 16) as u16),
        ]);
        assert!(
            normal[0].abs() < 0.001 && normal[1].abs() < 0.001 && normal[2] > 0.999,
            "centre normal should point back at the camera, was {:?}",
            normal
        );

        let depth = f32::from_bits(centre[2]);
        assert!(
            (depth - 3.5).abs() < 0.001,
            "centre depth should be the 3.5 unit camera distance, was {}",
            depth
        );
        assert_eq!(centre[3], 0, "centre material should be MAT_LAMBERTIAN");

        // A corner ray clears the sphere entirely and must read as background,
        // so the filter keeps the silhouette rather than blending across it.
        let corner = guide[0];
        assert_eq!(corner[3], 5, "corner material should be MAT_MISS");
        assert_eq!(
            f32::from_bits(corner[2]),
            1e7,
            "corner depth should be the far sentinel"
        );
    }

    /// The other half of the same contract: with nothing in the chain reading
    /// the guide, the tracer must not trace it.
    ///
    /// A guide ray is an extra ray per pixel, and a specular one up to seven --
    /// 9% of a drag frame on `create_test_scene` at 800x600, per
    /// `interactive_restart_frame_cost`. This pins the mechanism: the override
    /// takes `trace_guide` out of the module rather than skipping a store.
    ///
    /// `ColorOnly` is the trap: a denoiser bound to the G-buffer that reads
    /// nothing from it.
    #[test]
    fn test_guide_is_not_written_without_a_reader() {
        use crate::camera::CameraConfig;
        use crate::geo::transformation::NopTransformer;
        use crate::geo::vec3::Vec3;
        use crate::hittable::{Bvh, Hittables, Sphere};
        use crate::material::texture::SolidColor;
        use crate::material::{DiffuseLight, Lambertian};
        use crate::post::{DenoiseGuide, DenoisePostProcessor, PostProcessors};
        use crate::renderer::{RenderConfig, Renderer, Scene};
        use crate::util::wgpu_util::{get_result_from_buffer, get_wgpu_device_and_queue};
        use std::sync::mpsc::channel;

        let (device, queue) = get_wgpu_device_and_queue();

        const SIZE: u32 = 41;

        let guide_for = |post_processors: Vec<PostProcessors>| {
            let world: Vec<Hittables> = vec![
                Sphere::new(
                    Vec3::new(0., 0., 0.),
                    0.5,
                    Lambertian::new(SolidColor::new(1., 1., 0.).into(), None).into(),
                    &NopTransformer(),
                )
                .into(),
                Sphere::new(
                    Vec3::new(0., 100., 0.),
                    20.,
                    DiffuseLight::new(10., 10., 10., None).into(),
                    &NopTransformer(),
                )
                .into(),
            ];
            let scene = Scene {
                world: Bvh::new(world).into(),
                camera: CameraConfig {
                    vertical_fov_degrees: 20.,
                    aperture_size: 0.,
                    look_from: Vec3::new(0., 0., 4.),
                    look_at: Vec3::new(0., 0., 0.),
                    up: Vec3::new(0., 1., 0.),
                },
                background_color: Vec3::new(0.2, 0.3, 0.5),
                render_config: RenderConfig {
                    width: SIZE as usize,
                    height: SIZE as usize,
                    samples_per_pixel: 1,
                    ..Default::default()
                },
                post_processors,
            };

            let mut renderer = Renderer::new(scene, device, queue).unwrap();
            let (output_sender, output_receiver) = channel();
            let (_update_sender, update_receiver) = channel();
            let (_abort_sender, abort_receiver) = channel();
            renderer
                .render(&output_sender, &update_receiver, &abort_receiver, false)
                .unwrap();
            drop(output_sender);
            for _ in output_receiver {}

            let size = (SIZE * SIZE * 16) as u64;
            let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            encoder.copy_buffer_to_buffer(&renderer.gbuffer, 0, &staging_buffer, 0, size);
            queue.submit(Some(encoder.finish()));
            get_result_from_buffer::<[u32; 4]>(device, &staging_buffer)
        };

        let denoiser = |guide| {
            let p: PostProcessors = DenoisePostProcessor::new(1., None, Some(guide), device)
                .unwrap()
                .into();
            vec![p]
        };

        let written = guide_for(denoiser(DenoiseGuide::Full));
        assert!(
            written.iter().any(|g| g != &[0; 4]),
            "a chain that reads the guide must get one"
        );

        for (name, chain) in [
            ("no chain", vec![]),
            ("colour-only denoiser", denoiser(DenoiseGuide::ColorOnly)),
        ] {
            let guide = guide_for(chain);
            assert!(
                guide.iter().all(|g| g == &[0; 4]),
                "{} must leave the guide buffer untouched",
                name
            );
        }
    }

    /// The point of `trace_guide`: on a mirror the guide describes what is
    /// reflected, not the mirror. Folded once through a mirror so every slot
    /// has a different answer than the primary hit would have given.
    #[test]
    fn test_gbuffer_follows_specular_chain() {
        use crate::camera::CameraConfig;
        use crate::geo::transformation::NopTransformer;
        use crate::geo::vec3::Vec3;
        use crate::hittable::{Bvh, Hittables, Quad, Sphere};
        use crate::material::texture::SolidColor;
        use crate::material::{DiffuseLight, Lambertian, Metal};
        use crate::renderer::{RenderConfig, Renderer, Scene};
        use crate::util::wgpu_util::{get_result_from_buffer, get_wgpu_device_and_queue};
        use std::sync::mpsc::channel;

        let (device, queue) = get_wgpu_device_and_queue();

        const SIZE: u32 = 41;
        let render_config = RenderConfig {
            width: SIZE as usize,
            height: SIZE as usize,
            samples_per_pixel: 1,
            ..Default::default()
        };

        // Camera at z = 4 looking down -z at a mirror filling the z = 0 plane,
        // with a yellow sphere behind the camera at z = 8. The centre ray runs
        // 4 units to the mirror, reflects straight back along +z and runs 7.5
        // more to the sphere's near pole -- so the guide should report 11.5
        // units, the sphere's normal pointing back down -z at the mirror, and
        // the sphere's yellow dimmed by the mirror's half-grey.
        let world: Vec<Hittables> = vec![
            Quad::new(
                Vec3::new(-2., -2., 0.),
                Vec3::new(4., 0., 0.),
                Vec3::new(0., 4., 0.),
                Metal::new(SolidColor::new(0.5, 0.5, 0.5).into(), None, 0.).into(),
                &NopTransformer(),
            )
            .into(),
            Sphere::new(
                Vec3::new(0., 0., 8.),
                0.5,
                Lambertian::new(SolidColor::new(1., 1., 0.).into(), None).into(),
                &NopTransformer(),
            )
            .into(),
            // Off to the side of both the view ray and its reflection.
            Sphere::new(
                Vec3::new(0., 100., 0.),
                20.,
                DiffuseLight::new(10., 10., 10., None).into(),
                &NopTransformer(),
            )
            .into(),
        ];

        let scene = Scene {
            world: Bvh::new(world).into(),
            camera: CameraConfig {
                vertical_fov_degrees: 20.,
                aperture_size: 0.,
                look_from: Vec3::new(0., 0., 4.),
                look_at: Vec3::new(0., 0., 0.),
                up: Vec3::new(0., 1., 0.),
            },
            background_color: Vec3::new(0.2, 0.3, 0.5),
            render_config,
            post_processors: vec![guide_reader(device)],
        };

        let mut renderer = Renderer::new(scene, device, queue).unwrap();
        let (output_sender, output_receiver) = channel();
        let (_update_sender, update_receiver) = channel();
        let (_abort_sender, abort_receiver) = channel();
        renderer
            .render(&output_sender, &update_receiver, &abort_receiver, false)
            .unwrap();
        drop(output_sender);
        for _ in output_receiver {}

        let size = (SIZE * SIZE * 16) as u64;
        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(&renderer.gbuffer, 0, &staging_buffer, 0, size);
        queue.submit(Some(encoder.finish()));
        let guide: Vec<[u32; 4]> = get_result_from_buffer(device, &staging_buffer);

        let centre = guide[((SIZE / 2) * SIZE + SIZE / 2) as usize];

        let albedo = [
            (centre[0] & 0xff) as f32 / 255.,
            ((centre[0] >> 8) & 0xff) as f32 / 255.,
            ((centre[0] >> 16) & 0xff) as f32 / 255.,
        ];
        assert!(
            (albedo[0] - 0.5).abs() < 0.01 && (albedo[1] - 0.5).abs() < 0.01 && albedo[2] < 0.01,
            "centre albedo should be the sphere's yellow tinted by the mirror, was {:?}",
            albedo
        );

        let normal = oct_decode([
            f16_to_f32((centre[1] & 0xffff) as u16),
            f16_to_f32((centre[1] >> 16) as u16),
        ]);
        // The centre pixel of an odd-sized frame maps to exactly 0.5 in both
        // axes, so the guide ray is on-axis and hits the pole dead on. What is
        // left is one ULP of the f16 octahedral encoding (1/2048), not a
        // geometric error.
        assert!(
            normal[0].abs() < 0.001 && normal[1].abs() < 0.001 && normal[2] < -0.999,
            "centre normal should be the sphere's, facing back at the mirror, was {:?}",
            normal
        );

        let depth = f32::from_bits(centre[2]);
        assert!(
            (depth - 11.5).abs() < 0.001,
            "centre depth should be the whole 11.5 unit folded path, was {}",
            depth
        );
        assert_eq!(
            centre[3],
            (1 << 8),
            "centre should read as MAT_LAMBERTIAN behind one specular bounce"
        );

        // A corner ray hits the mirror too, but its reflection diverges past the
        // sphere -- still one specular bounce deep, so the filter can tell it
        // from background seen directly.
        let corner = guide[0];
        assert_eq!(
            corner[3],
            5 | (1 << 8),
            "corner should read as MAT_MISS behind one specular bounce"
        );
    }
}
