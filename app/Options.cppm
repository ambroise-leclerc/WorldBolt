// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.options
// Role: the command line of the workshop, parsed into a value the tests can check.

export module worldbolt.app.options;

import std;
import worldbolt.core;
import worldbolt.robot;

export namespace worldbolt::app {

enum class SourceKind : std::uint8_t { Synthetic, Simulated, Replay, Nifti, Dicom, MetaImage, Png, Camera };
/// Whether a source reads a file or a folder of images made elsewhere, whose origin and window the user can state.
[[nodiscard]] constexpr bool readsImages(SourceKind source) noexcept {
    return source == SourceKind::Nifti || source == SourceKind::Dicom || source == SourceKind::MetaImage || source == SourceKind::Png;
}
/// Whether what it reads does not say which modality produced it.
[[nodiscard]] constexpr bool needsModality(SourceKind source) noexcept { return readsImages(source) && source != SourceKind::Dicom; }
enum class ModelKind : std::uint8_t { Persistence, Linear, Learned, Shift, Filter, Recent };
/// What the simulated arm is guided by.
enum class GuideKind : std::uint8_t { Predicted, Observed, None };
/// Which backend computes a learned model. Fastest: the one on which a step of the model was
/// measured to be the fastest, among all those this machine can run.
/// `Half` is the reference backend with every tensor kept in 16-bit floats: never chosen as the
/// fastest, it is asked for to measure what that precision costs.
enum class BackendKind : std::uint8_t { Fastest, Reference, Avx2, Vulkan, Half, VulkanHalf };

/// Whether a kind of backend computes on an adapter, which can be named.
[[nodiscard]] constexpr bool computesOnACard(BackendKind kind) noexcept { return kind == BackendKind::Vulkan || kind == BackendKind::VulkanHalf; }
/// How the bytes of a weights file reach memory. Mapping: the reference lane.
enum class LaneKind : std::uint8_t { Mapping, Direct };

/// A file a session reads, with what the command line says of it.
struct OpenedOn {
    std::filesystem::path file{};
    SourceKind source{SourceKind::Replay};
    Modality modality{Modality::Unknown};
    Provenance origin{Provenance::Real};
    std::optional<std::pair<double, double>> window{};
};

/// The most cavities a simulated scene can be asked: as many as the source gives one.
constexpr std::size_t mostCavitiesAsked = 4;

struct Options {
    SourceKind source{SourceKind::Synthetic};
    ModelKind model{ModelKind::Persistence};
    /// With a recording that tells how the probe moved: the session is told nothing of it. It is how `worldbolt-train --score`
    /// measures what telling it changes; no option of `worldbolt` sets it, and an experiment does not hold it.
    bool untold{false};
    std::filesystem::path input;  ///< Recording to replay, volume to read, or an image or the folder of a series, of DICOM or of PNG.
    Modality modality{Modality::Unknown}; ///< Of a volume, which does not say it itself.
    Provenance origin{Provenance::Real};  ///< Of a volume: what its data was when it was produced.
    std::optional<std::pair<double, double>> window{}; ///< Of a volume: the values shown as black and as white.
    std::filesystem::path record; ///< Recording to write; empty: none.
    /// With --view: the file the window writes when it is asked to record, then the same with -2, -3 and so on. It is how
    /// a session is run, and no part of an experiment. Empty: the window has no control that records.
    std::filesystem::path recordAs;
    std::filesystem::path weights; ///< Weights of the learned model (--model learned), or of the one the interface offers.
    BackendKind backend{BackendKind::Fastest};
    std::optional<std::size_t> adapter{}; ///< With the Vulkan backend: the accelerator, as --probe numbers it.
    LaneKind lane{LaneKind::Mapping};     ///< The read lane the weights come through.
    FrameGeometry geometry{128, 128};
    /// Of the simulated source: how far the probe goes to each side, in metres, and how long one
    /// return trip takes, in seconds. Absent: the probe stays over the cavity.
    std::optional<std::pair<double, double>> probeSweep{};
    /// With the simulated source: how much the radius of the cavity changes, as a fraction of its
    /// value at rest. 0: tissue that stays in place. Not given: what the scene has.
    std::optional<double> pulsation{};
    /// With the simulated source: the number of the scene, 0 for the one of ADR-016.
    std::uint64_t scene{0};
    /// With the simulated source: how many cavities the scene has, those beside the first drawn from
    /// its number. They do not pulsate, and are carried by the tissue.
    std::size_t cavities{1};
    /// The second of them pulsates too, by a cycle drawn from the number of the scene.
    bool secondPulsates{false};
    /// A second predictor, which learns nothing, run on the same frames beside the model of the
    /// session. It changes nothing of what the session measures: it is how it is run, and no part
    /// of an experiment.
    std::optional<ModelKind> compare{};
    bool robot{false}; ///< With the simulated source: a simulated arm holds the probe.
    GuideKind guide{GuideKind::Predicted}; ///< With the arm: which frame guides it.
    /// With the arm guided by what the model predicts: how many frames further than the one being
    /// acquired the guidance looks. 0: at that frame.
    std::uint32_t anticipate{0};
    Anticipation anticipateBy{Anticipation::GoesOn}; ///< And how it finds where the cavity will be then.
    bool goOnUnseen{false}; ///< With a guide that learns how the cavity moves: whether it goes on while it finds none.
    std::uint32_t commandDelay{0}; ///< With the arm guided: the frames a command takes to reach it.
    TissueDrift drift{}; ///< With the arm: how the tissue drifts under it. Its seed is that of the session.
    std::optional<TissueDrift> outOfPlane{}; ///< With the arm: how the tissue also drifts across the plane of the image. Nothing: it stays in it.
    std::uint64_t frames{300};    ///< Steps to run; 0: until the source ends.
    std::uint64_t seed{1};
    bool ui{false};        ///< Serve the interface instead of printing a summary.
    bool noBrowser{false}; ///< With the interface: do not open the system browser.
    bool plan{false};      ///< With a learned model: print the whole plan it is computed with.
    bool view{false};         ///< Show the session in a native window, drawn on a card (ADR-017).
    bool beside{false};       ///< With --view: the page beside the scene, without trying to draw it over.
    bool detachSource{false}; ///< With --view: a second window for the source.
    bool measureAgain{false}; ///< With --view: measure the links of the machine now, whatever was kept from earlier runs.
    /// With --view: a training the window can start and follow (roadmap, T7 and A8). The
    /// recordings to learn from, the one kept apart, the weights file to write, its steps, the
    /// frames ahead it is trained on, and whether the model is told the motion of the probe.
    std::vector<std::filesystem::path> trainOn;
    std::filesystem::path trainValidation;
    std::filesystem::path trainOutput;
    std::uint64_t trainSteps{6000};
    std::size_t trainAhead{1};
    bool trainActions{false};
    bool trainLoop{false}; ///< Judge each candidate as a guide of the simulated arm, and choose the weights on both.
    std::vector<std::filesystem::path> trainChooseOn; ///< Recordings it does not learn from, on which the weights written are chosen.
    bool trainCandidates{false}; ///< Keep each candidate as a weights file of its own, which the window can put in the session.
    std::uint64_t closeAfter{0}; ///< With --view: seconds after which the windows close by themselves. 0: when the user closes them.
    bool events{false};    ///< Print what the engine published of the run: what moved, what was computed, what each part of a step took.
    std::filesystem::path eventsFile; ///< Write every event the engine publishes during the run to this file. Empty: to none.
    bool probe{false};     ///< Print the inventory of the machine and its measured links, then stop.
    bool underLoad{false}; ///< With the probe, or for the view of the machine: each link between memories is measured again while the other logical processors compute.
    std::filesystem::path probeRead; ///< With the probe: a file whose storage is read directly.
    bool graph{false}; ///< Print the graph of the session, then stop: no frame is run.
    std::filesystem::path readArm;           ///< The serial port of a real arm to read, then stop; with --view, to show beside the session. It is never moved (ADR-025).
    bool chooseArm{false};                   ///< That arm, and the camera that watches it, are chosen in the window among what is plugged in.
    std::filesystem::path armProgram;        ///< The program that moves that arm (worldbolt-arm), which the window may start when a person arms it. Empty: it cannot be armed.
    std::filesystem::path armRecord;         ///< The file everything said to and by that program is added to.
    std::optional<std::string> armWouldGo{}; ///< Print the moves that would lead the arm there, which are not sent, then stop; with --view, show them.
    std::filesystem::path measureCard;       ///< The camera that sees two printed cards: measure how far one goes, then stop (ADR-027).
    std::filesystem::path armCamera;         ///< The camera that watches the cards beside a real arm that can be moved.
    double cardSide{0.0};                    ///< Millimetres between two neighbouring discs of a card, as they were measured on the paper.
    std::uint64_t cardSeconds{3};            ///< How long each measure looks.
    std::filesystem::path weightsInfo; ///< Print what this weights file holds, then stop.
    /// Score the video model of this weights file on clips of the source, in its latent space, then stop.
    std::filesystem::path videoAhead;
    std::array<std::size_t, 3> videoClip{8, 8, 4}; ///< Frames seen, frames to predict, and one frame kept in so many.
    std::size_t videoClips{4};
    /// Instead of scoring it, ask its tokens for the phase of the simulated cavity: clips to fit a line on, and to try it on.
    std::optional<std::pair<std::size_t, std::size_t>> videoPhase;
    /// With --view: a video model that follows the frames of the session, whose tokens the window shows.
    std::filesystem::path videoLatents;
    /// Print what the image encoder of this weights file is, what it asks of a backend, and the
    /// plan it is given on this machine, then stop.
    std::filesystem::path eventsRead;           ///< Tell the run whose events this file holds, then stop; in a window, show it beside the session.
    std::optional<std::uint64_t> eventsStep;    ///< And of that run, this step only, event by event. Counted from 1.
    std::filesystem::path encoderInfo;
    /// With `encoderInfo`, the clips a line is fitted on and those it is tried on to tell the phase of the simulated cavity.
    std::optional<std::pair<std::size_t, std::size_t>> encoderPhase;
    std::size_t encoderHeads{6}; ///< The heads of each of its attentions, which its weights do not say.
    /// With --encoder-info: the weights are those of a video encoder, described for a video of this many frames, each a
    /// square of this side in pixels.
    std::optional<std::pair<std::size_t, std::size_t>> encoderVideo;
    /// With --encoder-info and --backend: the encoder is also computed by two backends, that one
    /// for its first blocks, as many as the number here, and the backend named here for the rest.
    std::optional<std::pair<std::size_t, BackendKind>> encoderSplit;
    /// With --encoder-info and --backend: the encoder is also shared out between that backend, which
    /// may hold at most this many bytes, and the one named here, the way measured to be the fastest.
    std::optional<std::pair<std::uint64_t, BackendKind>> encoderWithin;
    bool encoderByParts{false}; ///< With --encoder-info: its weights are read part by part, through the lane, and never held whole.
    std::filesystem::path savePlan;    ///< With --encoder-within, or a session of the learned model: write the plan that is taken to this new file.
    std::filesystem::path modelPlan;   ///< Compute the learned model as this plan says, and choose nothing.
    /// The learned model shared out: who computes its encoder, its predictor and its decoder.
    std::optional<std::array<BackendKind, 3>> bricks;
    /// The same, for the plan an experiment holds: the text of its file. It is no option of the command line.
    std::string modelPlanText;

    /// Whether a plan says who computes the learned model.
    [[nodiscard]] bool planned() const noexcept { return !modelPlan.empty() || !modelPlanText.empty(); }
    /// Lets the plan go: it was made for other weights, or another backend is asked for.
    void withoutPlan() noexcept {
        modelPlan.clear();
        modelPlanText.clear();
    }
    std::filesystem::path encoderPlan; ///< With --encoder-info: compute the encoder as this plan says, and choose nothing.
    /// With --view: a folder whose recordings, volumes and images the window offers as the source of the session. It is
    /// how a session is run, and no part of an experiment, which names the file it read.
    std::filesystem::path recordings;
    /// The file the window was opened on, when it reads one, and what it was said to be: set by the
    /// conductor, so that the window can come back to it when it is not one of that folder it can
    /// offer. No option gives it.
    OpenedOn openedOn;
    /// With --view: a folder whose experiment files the window offers to open.
    std::filesystem::path experiments;
    /// The experiment file the session is that of: its options came from it (`worldbolt.app.experiment`).
    std::filesystem::path experiment;
    /// Write the experiment of the session, with what it measured, to this file once it has run.
    std::filesystem::path saveExperiment;
    bool help{false};
};

constexpr std::string_view usage =
    "Usage: worldbolt [options]\n"
    "\n"
    "  --source synthetic|simulated|replay|nifti|dicom|mha|png|camera\n"
    "                              where frames come from (default: synthetic). synthetic is a test\n"
    "                              pattern; simulated computes ultrasound images from a physical model;\n"
    "                              camera reads a camera joined to this machine, in greys: it sees\n"
    "                              whoever is before it, and --record keeps what it saw\n"
    "  --input PATH                recording to replay, NIfTI volume (.nii) to read slice by slice,\n"
    "                              DICOM image, folder that holds the DICOM images of one series,\n"
    "                              MetaImage file (.mha) to read frame by frame, or PNG image of greys\n"
    "                              or folder of them, read in the order of their names; or the device\n"
    "                              of a camera, such as /dev/video0\n"
    "  --modality ultrasound|radiograph|ct|mr\n"
    "                              what produced a NIfTI volume, a MetaImage file or PNG images, which\n"
    "                              the file does not say\n"
    "  --origin real|synthetic|simulated\n"
    "                              what the data of a volume or of images is (default: real)\n"
    "  --window LOW:HIGH           values shown as black and as white (default: the range of a volume;\n"
    "                              for DICOM images the window they state, or else their range; for PNG\n"
    "                              images 0 and the largest grey their format can hold)\n"
    "  --experiments FOLDER        with --view, the window offers to open the experiments of FOLDER, files\n"
    "                              whose names end in .wbexp, and says whether each gives the figures it\n"
    "                              was saved with\n"
    "  --recordings FOLDER         with --view, the window offers the files of FOLDER as the source of the\n"
    "                              session, by their names: recordings (.wbrec), NIfTI volumes (.nii),\n"
    "                              MetaImage files (.mha), DICOM images (.dcm) and PNG images (.png); and\n"
    "                              the folders in it that hold DICOM or PNG images, each as one series\n"
    "  --compare persistence|linear|filter|recent|shift\n"
    "                              run that predictor, which learns nothing, on the same frames beside the\n"
    "                              model, and give both errors over the frames both had predicted\n"
    "  --model persistence|linear|filter|recent|learned|shift\n"
    "                              the predictor (default: persistence). filter is a weighted sum of the\n"
    "                              7 x 7 pixels around each in the last two frames, fitted on the frames\n"
    "                              of the session as they come. recent is the same fitted on the last\n"
    "                              frames only, place by place: it goes by how the image moves now.\n"
    "                              shift is persistence told how far the probe moved, with the simulated\n"
    "                              source or with a recording that tells it\n"
    "  --weights FILE              weights of the learned predictor (safetensors)\n"
    "  --robot                     with --source simulated, a simulated arm holds the probe over tissue\n"
    "                              that drifts, and is guided by the frames. Nothing real is moved\n"
    "  --guide predicted|observed|none\n"
    "                              with --robot, what guides the arm: the frame the model predicts, as a\n"
    "                              system one frame late would have it (default); the frame just\n"
    "                              acquired; or nothing\n"
    "  --anticipate N              with --robot guided by what the model predicts: the guidance looks at\n"
    "                              the frame the model predicts N frames further than the one being\n"
    "                              acquired, to command the arm to where the cavity is expected to be\n"
    "  --anticipate-by moving|staying|tracking|learning\n"
    "                              with --anticipate, how: in the frame predicted for a probe that goes on\n"
    "                              moving as it last did (default), or that stays where it is; or from a\n"
    "                              straight line through where the cavity was over the last 8 frames;\n"
    "                              or by how it moved so far, learned as the frames come\n"
    "  --go-on-unseen              with --anticipate-by learning: while the cavity is not found, the arm is\n"
    "                              commanded to where what was learned says it is, and is not left its\n"
    "                              last command\n"
    "  --command-delay N           with --robot guided: a command reaches the arm N frames after it is\n"
    "                              given, 1 to 30, as over a link that takes time (default: at once)\n"
    "  --drift MM:SECONDS[:regular|resting|uneven]\n"
    "                              with --robot, the tissue drifts MM millimetres to each side and back\n"
    "                              in SECONDS (default: 4:4), regularly (default), resting on one side as\n"
    "                              breathing does, or so with no two cycles alike\n"
    "  --out-of-plane MM:SECONDS[:regular|resting|uneven]\n"
    "                              with --robot, the tissue also drifts so across the plane of the\n"
    "                              image, 50 mm at most: the plane cuts less of the cavity, a sphere of\n"
    "                              8 mm of radius, then none of it. The arm cannot follow there\n"
    "  --backend fastest|reference|avx2|vulkan|half|vulkan-half\n"
    "                              what computes the learned predictor (default: fastest, the one on\n"
    "                              which a step is measured to be the fastest when the workshop starts)\n"
    "                              half is the reference with every tensor kept in 16-bit floats: no\n"
    "                              faster, it is there to measure what that precision costs\n"
    "                              vulkan-half holds the tensors in 16-bit floats on a card and sums in\n"
    "                              them there. Neither is ever chosen by fastest: they give other figures\n"
    "  --adapter N                 with --backend vulkan or vulkan-half, the accelerator numbered N by --probe\n"
    "                              (default: the first one a Vulkan driver shows that is a card)\n"
    "  --lane mapping|direct       how the weights are read: through the mapping of the file, or by\n"
    "                              direct reads past the page cache (default: mapping)\n"
    "  --bricks ENC:PRED:DEC       with a learned predictor, compute its encoder, its predictor and its\n"
    "                              decoder each on the backend named: vulkan:avx2:vulkan. It is no plan:\n"
    "                              nothing measured that it is worth what crosses between them. With\n"
    "                              --save-plan, one that shares the model between two backends is kept\n"
    "  --save-plan FILE            with a learned predictor and no window, write the plan it is computed with\n"
    "                              to FILE, which must not exist\n"
    "  --model-plan FILE           with a learned predictor, compute it as the plan of FILE says, and choose\n"
    "                              nothing. A plan made for other weights, another size of frames, another\n"
    "                              device or driver is refused\n"
    "  --plan                      with a learned predictor, print the whole plan it is computed with\n"
    "  --view                      show the session in a native window: the observed frame, the prediction\n"
    "                              and their difference, drawn on a card, under a panel (Linux, GTK 4)\n"
    "  --beside                    with --view, the panel beside the scene and not over it\n"
    "  --detach-source             with --view, a second window for the source alone\n"
    "  --close-after S             with --view, close the windows after S seconds (default: when you close them)\n"
    "  --measure-again             with --view, measure the links of the machine now: by default a measure\n"
    "                              made on this machine in an earlier run is used again, with its day\n"
    "  --train RECORDING           with --view, a training the window starts and shows, as worldbolt-train\n"
    "                              runs it: a recording to learn from; give it once for each recording\n"
    "  --train-validation FILE     the recording kept out of that training, on which its candidates are measured\n"
    "  --train-output FILE         the weights file it writes when it ends; a file that exists is never\n"
    "                              written over\n"
    "  --train-steps N             its steps (default: 6000)\n"
    "  --train-ahead N             the frames ahead it is trained on, 1 to 16 (default: 1, the next frame)\n"
    "  --train-actions             train the model that is told how the probe moved\n"
    "  --train-choose-on RECORDING a recording that training does not learn from, as many times as there\n"
    "                              are: the weights written are those that do best on them, among those\n"
    "                              better than both persistences on the recording kept apart\n"
    "  --train-loop                judge each candidate of that training as a guide of the simulated arm,\n"
    "                              and write the weights of the best among those that predict better than\n"
    "                              both persistences. Nothing real is moved\n"
    "  --train-candidates          keep each candidate of that training as a weights file of its own,\n"
    "                              beside --train-output: the window can then put any of them in the\n"
    "                              session, the training still running\n"
    "  --events                    print what the engine published of the run: bytes moved, kernels and\n"
    "                              batches, memory held, and the time of each part of a step\n"
    "  --events-file FILE          write every event the engine publishes during the run to FILE, as\n"
    "                              text, one event a line. With --view: those of every session started\n"
    "                              from the window, and of what the window draws\n"
    "  --events-read FILE          tell again the run whose events FILE holds: what each executor did,\n"
    "                              what each memory held, how long its steps took and which was the\n"
    "                              longest. Nothing is computed again. Used alone, or with --view: the\n"
    "                              window then has a view of that run beside its session, step by step\n"
    "  --events-step N             with --events-read, tell the step numbered N, event by event; with\n"
    "                              --view, the step that is shown first\n"
    "  --frames N                  steps to run, 0 until the source ends (default: 300)\n"
    "  --size WIDTHxHEIGHT         geometry of the synthetic or simulated source, or of the frames made of\n"
    "                              the middle of the images of a camera (default: 128x128)\n"
    "  --seed N                    seed of the synthetic or simulated source (default: 1)\n"
    "  --probe-sweep MM:SECONDS    with --source simulated, the probe goes MM millimetres to each side\n"
    "                              and back in SECONDS (default: it stays over the cavity)\n"
    "  --scene N                   with --source simulated, the scene numbered N: where the cavity is, its\n"
    "                              size, how it pulsates, the probe and the tissue are drawn from N, the\n"
    "                              same for the same N (default: 0, the scene of ADR-016). A seed changes\n"
    "                              the grain of the tissue, a scene what is looked at\n"
    "  --second-cavity             with --source simulated, the scene has a second cavity, drawn from its\n"
    "                              number: it does not pulsate, and the tissue carries it as the first\n"
    "                              does. A scene with no room for one is refused\n"
    "  --cavities N                with --source simulated, the scene has N cavities, from 1 to 4: one that\n"
    "                              pulsates and others as that of --second-cavity, which is --cavities 2\n"
    "  --second-pulsates           with --second-cavity or --cavities, the second cavity pulsates too, by a\n"
    "                              cycle of its own drawn from the number of the scene\n"
    "  --pulsation FRACTION        with --source simulated, how much the radius of the cavity changes,\n"
    "                              from 0, tissue that stays in place, to 0.5 (default: 0.2, or what the\n"
    "                              scene draws)\n"
    "  --record FILE               write the observed frames to a recording\n"
    "  --record-as FILE            with --view, the window has a control that starts a recording and ends\n"
    "                              it, as many times as wanted: to FILE, then to FILE-2, FILE-3 and so\n"
    "                              on. A file that exists is not written over\n"
    "  --ui                        open the interface instead of printing a summary\n"
    "  --no-browser                with --ui, serve the interface without opening a browser\n"
    "  --probe                     print what the machine is made of and the links measured on it\n"
    "  --probe-read FILE           with the probe, also read FILE directly to measure its storage\n"
    "  --under-load                with the probe, or for the view of the machine with --view, measure each\n"
    "                              link between memories a second time while every other logical\n"
    "                              processor computes\n"
    "  --graph                     print the session as a graph, a Mermaid flowchart: what is joined, on\n"
    "                              what each brick is computed and what is moved. The session is made\n"
    "                              ready on this machine, and no frame is run\n"
    "  --read-arm DEVICE           ask a real arm at a serial port, such as /dev/ttyACM0, where it is and\n"
    "                              what it is, and print everything that was sent and received. It is not\n"
    "                              moved: this program holds no command that moves it. Be beside it all\n"
    "                              the same: whether opening its port starts it again is not known.\n"
    "                              Used alone, or with --view: the window then has a view of it beside the\n"
    "                              session, which reads it once, and again when it is asked\n"
    "  --arm-program FILE          the program that MOVES that arm, worldbolt-arm, which is not built by\n"
    "                              default. With it, a person beside the arm can arm it in the window, for\n"
    "                              one run, and ask for one move of 4 mm at a time. Its power switch is\n"
    "                              the emergency stop. Used with --view, --read-arm and --arm-record\n"
    "  --arm-record FILE           where everything that is asked, sent and received is added, with its\n"
    "                              time: nothing is armed without it\n"
    "  --choose-arm                in place of --read-arm: the arm, and the camera that measures it, are\n"
    "                              chosen in the window among what is plugged in. Nothing is opened\n"
    "                              before Connect is pressed\n"
    "  --arm-camera DEVICE         with it, a camera that watches two printed cards beside the arm: the\n"
    "                              window shows what it sees, and measures each move by itself. Used with\n"
    "                              --card-side. No image is kept\n"
    "  --arm-would-go X,Y,Z        print the moves that would lead the arm there, in millimetres, from\n"
    "                              where it says it is with --read-arm, from its origin without. None is\n"
    "                              sent\n"
    "  --measure-card DEVICE       measure with a camera, such as /dev/video0, how far a printed card went\n"
    "                              between two moments, beside a second card that stays. You say when, in\n"
    "                              the terminal. No image is kept, and nothing is sent to an arm. The\n"
    "                              sheet to print is docs/bench/measuring-cards.svg\n"
    "  --card-side MM              what you measured on the paper between the middles of two neighbouring\n"
    "                              discs, from 5 to 200: 20 when the printer changed nothing\n"
    "  --card-seconds N            how long each measure looks, from 1 to 600 (default: 3)\n"
    "  --weights-info FILE         print what a safetensors file holds, from its header alone: its\n"
    "                              tensors, their element types and what the engine reads of them\n"
    "  --encoder-info FILE         print what the image encoder of a safetensors file is, what it asks of\n"
    "                              a backend, and the plan it is given on this machine: left to choose,\n"
    "                              on the backend where one encoding is measured to be the fastest; with\n"
    "                              --backend, on that one. An image encoder predicts nothing\n"
    "  --encoder-heads N           with --encoder-info, the heads of its attentions, which the weights do\n"
    "                              not say (default: 6, and 16 with --encoder-video)\n"
    "  --encoder-phase FIT:TEST    with --encoder-info, --backend and --source simulated, ask instead whether\n"
    "                              the phase of the cavity's cycle can be told from the tokens of an image,\n"
    "                              and of two: by a straight line fitted on FIT clips and tried on TEST others\n"
    "  --encoder-video FRAMES:SIDE with --encoder-info, for the weights of a video encoder: what it is,\n"
    "                              what it asks for a video of FRAMES frames of SIDE x SIDE pixels, and the\n"
    "                              plan it is given, as for an image encoder\n"
    "  --encoder-split N:BACKEND   with --encoder-info and --backend, also compute the encoder with two\n"
    "                              backends: its first N blocks on that of --backend, the others on\n"
    "                              BACKEND (one of --backend, but fastest), and say what one image\n"
    "                              takes and what crosses from one to the other\n"
    "  --encoder-within MIB:BACKEND\n"
    "                              with --encoder-info and --backend, share the encoder out so that the\n"
    "                              backend of --backend holds at most MIB mebibytes, its last blocks on\n"
    "                              BACKEND: every way that stays within it is measured, and the fastest taken\n"
    "  --save-plan FILE            with --encoder-within, write the plan that was taken to FILE: who computes\n"
    "                              which blocks, and what moves at each image. A file that exists is not\n"
    "                              written over\n"
    "  --encoder-plan FILE         with --encoder-info, compute the encoder as the plan of FILE says, and\n"
    "                              choose nothing. A plan made for other weights, another device or\n"
    "                              another driver is refused with the reason\n"
    "  --by-parts                  with --encoder-info, read the weights part by part, through the lane of\n"
    "                              --lane, instead of whole: each block is given back once it is placed\n"
    "  --video-ahead FILE          score a video model that predicts in its latent space, whose weights FILE\n"
    "                              holds, on clips of --source: some frames are encoded alone, the tokens\n"
    "                              of those that follow are predicted, then compared with theirs, beside\n"
    "                              predictors that learn nothing. With --backend, which has to be named\n"
    "  --video-latents FILE        with --view, show the tokens a video model gives of the last frames of the\n"
    "                              session and those it predicts, on a card unless --backend names another\n"
    "  --video-clip SEEN:AHEAD:EVERY\n"
    "                              with --video-ahead or --video-latents, the frames of a clip that are seen and those that\n"
    "                              are predicted, one frame of the source in EVERY (default: 8:8:4)\n"
    "  --video-clips N             with --video-ahead, how many clips, one after the other (default: 4)\n"
    "  --video-phase FIT:TEST      with --video-ahead and --source simulated, ask instead whether the phase\n"
    "                              of the cavity's cycle can be told from its tokens: by a straight line\n"
    "                              fitted on FIT clips and tried on TEST others\n"
    "  --save-experiment FILE      once the session has run, write what it is made of and what it measured\n"
    "                              to FILE: its source, its model and what computes it, its arm, its\n"
    "                              frames. A file that exists is not written over. With --view, the\n"
    "                              window has a button that saves the session as it stands, up to the\n"
    "                              frame it has reached: to FILE, then to FILE-2, FILE-3 and so on\n"
    "  --experiment FILE           run the experiment of FILE again, and say whether its figures are those\n"
    "                              it was saved with. Beside it the command line says only how it is run:\n"
    "                              in a window, with a file of events, and so on\n"
    "  --help                      print this text\n";

/// The backend of a name that names one, and not a way to choose.
[[nodiscard]] std::optional<BackendKind> backendNamed(std::string_view name) {
    return name == "reference" ? std::optional{BackendKind::Reference}
           : name == "avx2"    ? std::optional{BackendKind::Avx2}
           : name == "vulkan"  ? std::optional{BackendKind::Vulkan}
           : name == "half"    ? std::optional{BackendKind::Half}
           : name == "vulkan-half" ? std::optional{BackendKind::VulkanHalf}
                                   : std::nullopt;
}

/// The name `backendNamed` reads, or "fastest".
[[nodiscard]] std::string_view nameOf(BackendKind kind) {
    switch (kind) {
    case BackendKind::Reference: return "reference";
    case BackendKind::Avx2: return "avx2";
    case BackendKind::Vulkan: return "vulkan";
    case BackendKind::Half: return "half";
    case BackendKind::VulkanHalf: return "vulkan-half";
    case BackendKind::Fastest: break;
    }
    return "fastest";
}

/// Whether `file` is, or would be, in `folder` or in a folder of it. False when `folder` is not one.
[[nodiscard]] bool isWithin(const std::filesystem::path& file, const std::filesystem::path& folder) {
    std::error_code ignored;
    if (file.empty() || folder.empty() || !std::filesystem::is_directory(folder, ignored)) {
        return false;
    }
    const auto inside = std::filesystem::weakly_canonical(std::filesystem::absolute(file, ignored), ignored)
                            .lexically_relative(std::filesystem::weakly_canonical(std::filesystem::absolute(folder, ignored), ignored));
    return !inside.empty() && *inside.begin() != "..";
}

template <typename Integer>
[[nodiscard]] std::optional<Integer> parseInteger(std::string_view text) {
    Integer value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        return std::nullopt;
    }
    return value;
}

[[nodiscard]] inline Result<Options> parseOptions(std::span<const std::string_view> arguments) {
    Options options;
    bool modalityGiven = false;
    bool originGiven = false;
    bool laneGiven = false;
    bool driftGiven = false;
    bool guideGiven = false;
    bool pulsationGiven = false;
    bool headsGiven = false;
    bool trainingTuned = false;
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        const std::string_view argument = arguments[i];
        const auto value = [&]() -> Result<std::string_view> {
            if (i + 1 >= arguments.size()) {
                return fail(ErrorCode::InvalidArgument, std::format("{} needs a value", argument));
            }
            return arguments[++i];
        };
        if (argument == "--help" || argument == "-h") {
            options.help = true;
        } else if (argument == "--ui") {
            options.ui = true;
        } else if (argument == "--no-browser") {
            options.noBrowser = true;
        } else if (argument == "--plan") {
            options.plan = true;
        } else if (argument == "--events") {
            options.events = true;
        } else if (argument == "--events-file") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            options.eventsFile = *text;
        } else if (argument == "--view") {
            options.view = true;
        } else if (argument == "--beside") {
            options.beside = true;
        } else if (argument == "--detach-source") {
            options.detachSource = true;

        } else if (argument == "--probe") {
            options.probe = true;
        } else if (argument == "--graph") {
            options.graph = true;
        } else if (argument == "--read-arm") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (text->empty()) {
                return fail(ErrorCode::InvalidArgument, "--read-arm needs the serial port of the arm, such as /dev/ttyACM0: none is looked for");
            }
            options.readArm = *text;
        } else if (argument == "--arm-program" || argument == "--arm-record") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (text->empty()) {
                return fail(ErrorCode::InvalidArgument, std::format("{} needs a file", argument));
            }
            (argument == "--arm-program" ? options.armProgram : options.armRecord) = *text;
        } else if (argument == "--measure-card") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (text->empty()) {
                return fail(ErrorCode::InvalidArgument, "--measure-card needs the device of a camera, such as /dev/video0: none is looked for");
            }
            options.measureCard = *text;
        } else if (argument == "--choose-arm") {
            options.chooseArm = true;
        } else if (argument == "--arm-camera") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (text->empty()) {
                return fail(ErrorCode::InvalidArgument, "--arm-camera needs the device of a camera, such as /dev/video0: none is looked for");
            }
            options.armCamera = *text;
        } else if (argument == "--card-side") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto [end, wrong] = std::from_chars(text->data(), text->data() + text->size(), options.cardSide);
            if (wrong != std::errc{} || end != text->data() + text->size() || !(options.cardSide >= 5.0 && options.cardSide <= 200.0)) {
                return fail(ErrorCode::InvalidArgument, std::format("--card-side needs what was measured on the paper, in millimetres from 5 to 200, not '{}'", *text));
            }
        } else if (argument == "--card-seconds") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto [end, wrong] = std::from_chars(text->data(), text->data() + text->size(), options.cardSeconds);
            if (wrong != std::errc{} || end != text->data() + text->size() || options.cardSeconds < 1 || options.cardSeconds > 600) {
                return fail(ErrorCode::InvalidArgument, std::format("--card-seconds needs a whole number from 1 to 600, not '{}'", *text));
            }
        } else if (argument == "--arm-would-go") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            options.armWouldGo = *text;
        } else if (argument == "--weights-info") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            options.weightsInfo = *text;
        } else if (argument == "--events-read") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            options.eventsRead = *text;
        } else if (argument == "--events-step") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto step = parseInteger<std::uint64_t>(*text);
            if (!step || *step == 0) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not the number of a step, counted from 1", *text));
            }
            options.eventsStep = *step;
        } else if (argument == "--encoder-info") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            options.encoderInfo = *text;
        } else if (argument == "--video-ahead") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (text->empty()) {
                return fail(ErrorCode::InvalidArgument, "--video-ahead needs the name of a file");
            }
            options.videoAhead = *text;
        } else if (argument == "--video-latents") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (text->empty()) {
                return fail(ErrorCode::InvalidArgument, "--video-latents needs the name of a file");
            }
            options.videoLatents = *text;
        } else if (argument == "--video-clip") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const std::size_t first = text->find(':');
            const std::size_t second = first == std::string_view::npos ? first : text->find(':', first + 1);
            std::array<std::optional<std::size_t>, 3> parts{};
            if (second != std::string_view::npos) {
                parts = {parseInteger<std::size_t>(text->substr(0, first)), parseInteger<std::size_t>(text->substr(first + 1, second - first - 1)),
                         parseInteger<std::size_t>(text->substr(second + 1))};
            }
            if (std::ranges::any_of(parts, [](const auto& part) { return !part || *part == 0 || *part > 128; })) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not three numbers from 1 to 128: frames seen, frames ahead, and one frame in so many", *text));
            }
            options.videoClip = {*parts[0], *parts[1], *parts[2]};
        } else if (argument == "--video-phase" || argument == "--encoder-phase") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const std::size_t colon = text->find(':');
            const auto fit = colon == std::string_view::npos ? std::optional<std::size_t>{} : parseInteger<std::size_t>(text->substr(0, colon));
            const auto test = colon == std::string_view::npos ? std::optional<std::size_t>{} : parseInteger<std::size_t>(text->substr(colon + 1));
            if (!fit || !test || *fit < 2 || *test == 0 || *fit > 1000 || *test > 1000) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a number of clips to fit from 2 to 1000, a colon and a number to try from 1 to 1000", *text));
            }
            (argument == "--video-phase" ? options.videoPhase : options.encoderPhase) = std::pair{*fit, *test};
        } else if (argument == "--video-clips") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto clips = parseInteger<std::size_t>(*text);
            if (!clips || *clips == 0 || *clips > 1000) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a number of clips between 1 and 1000", *text));
            }
            options.videoClips = *clips;
        } else if (argument == "--by-parts") {
            options.encoderByParts = true;
        } else if (argument == "--encoder-heads") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto heads = parseInteger<std::size_t>(*text);
            if (!heads || *heads == 0 || *heads > 1024) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a number of heads between 1 and 1024", *text));
            }
            options.encoderHeads = *heads;
            headsGiven = true;
        } else if (argument == "--encoder-video") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const std::size_t colon = text->find(':');
            const auto frames = colon == std::string_view::npos ? std::optional<std::size_t>{} : parseInteger<std::size_t>(text->substr(0, colon));
            const auto side = colon == std::string_view::npos ? std::optional<std::size_t>{} : parseInteger<std::size_t>(text->substr(colon + 1));
            if (!frames || !side || *frames == 0 || *side == 0 || *frames > 256 || *side > 1024) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a number of frames up to 256, a colon and a side in pixels up to 1024", *text));
            }
            options.encoderVideo = std::pair{*frames, *side};
        } else if (argument == "--encoder-split") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const std::size_t colon = text->find(':');
            const auto blocks = colon == std::string_view::npos ? std::optional<std::size_t>{} : parseInteger<std::size_t>(text->substr(0, colon));
            const std::string_view named = colon == std::string_view::npos ? std::string_view{} : text->substr(colon + 1);
            const std::optional<BackendKind> second = backendNamed(named);
            if (!blocks || *blocks == 0 || *blocks > 4096 || !second) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a number of blocks, a colon and a backend among reference, avx2, vulkan, half and vulkan-half", *text));
            }
            options.encoderSplit = std::pair{*blocks, *second};
        } else if (argument == "--encoder-within") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const std::size_t colon = text->find(':');
            const auto mebibytes = colon == std::string_view::npos ? std::optional<std::uint64_t>{} : parseInteger<std::uint64_t>(text->substr(0, colon));
            const auto second = colon == std::string_view::npos ? std::optional<BackendKind>{} : backendNamed(text->substr(colon + 1));
            if (!mebibytes || *mebibytes == 0 || *mebibytes > (1ULL << 30) || !second) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a number of mebibytes, a colon and a backend among reference, avx2, vulkan, half and vulkan-half", *text));
            }
            options.encoderWithin = std::pair{*mebibytes << 20, *second};
        } else if (argument == "--save-plan" || argument == "--encoder-plan" || argument == "--model-plan") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (text->empty()) {
                return fail(ErrorCode::InvalidArgument, std::format("{} needs the name of a file", argument));
            }
            (argument == "--save-plan" ? options.savePlan : argument == "--model-plan" ? options.modelPlan : options.encoderPlan) = *text;
        } else if (argument == "--experiment" || argument == "--save-experiment") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            (argument == "--experiment" ? options.experiment : options.saveExperiment) = *text;
        } else if (argument == "--under-load") {
            options.underLoad = true;
        } else if (argument == "--probe-read") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            options.probe = true;
            options.probeRead = *text;
        } else if (argument == "--source") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (*text == "synthetic") {
                options.source = SourceKind::Synthetic;
            } else if (*text == "simulated") {
                options.source = SourceKind::Simulated;
            } else if (*text == "replay") {
                options.source = SourceKind::Replay;
            } else if (*text == "nifti") {
                options.source = SourceKind::Nifti;
            } else if (*text == "dicom") {
                options.source = SourceKind::Dicom;
            } else if (*text == "mha") {
                options.source = SourceKind::MetaImage;
            } else if (*text == "png") {
                options.source = SourceKind::Png;
            } else if (*text == "camera") {
                options.source = SourceKind::Camera;
            } else {
                return fail(ErrorCode::InvalidArgument, std::format("unknown source '{}'", *text));
            }
        } else if (argument == "--compare") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (*text == "persistence") {
                options.compare = ModelKind::Persistence;
            } else if (*text == "linear") {
                options.compare = ModelKind::Linear;
            } else if (*text == "shift") {
                options.compare = ModelKind::Shift;
            } else if (*text == "filter") {
                options.compare = ModelKind::Filter;
            } else if (*text == "recent") {
                options.compare = ModelKind::Recent;
            } else {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a predictor to compare with: persistence, linear, filter, recent or shift", *text));
            }
        } else if (argument == "--model") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (*text == "persistence") {
                options.model = ModelKind::Persistence;
            } else if (*text == "linear") {
                options.model = ModelKind::Linear;
            } else if (*text == "learned") {
                options.model = ModelKind::Learned;
            } else if (*text == "shift") {
                options.model = ModelKind::Shift;
            } else if (*text == "filter") {
                options.model = ModelKind::Filter;
            } else if (*text == "recent") {
                options.model = ModelKind::Recent;
            } else {
                return fail(ErrorCode::InvalidArgument, std::format("unknown model '{}'", *text));
            }
        } else if (argument == "--recordings" || argument == "--experiments") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            (argument == "--recordings" ? options.recordings : options.experiments) = *text;
        } else if (argument == "--input") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            options.input = *text;
        } else if (argument == "--modality") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (*text == "ultrasound") {
                options.modality = Modality::Ultrasound;
            } else if (*text == "radiograph") {
                options.modality = Modality::Radiograph;
            } else if (*text == "ct") {
                options.modality = Modality::ComputedTomography;
            } else if (*text == "mr") {
                options.modality = Modality::MagneticResonance;
            } else {
                return fail(ErrorCode::InvalidArgument, std::format("unknown modality '{}'", *text));
            }
            modalityGiven = true;
        } else if (argument == "--origin") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (*text == "real") {
                options.origin = Provenance::Real;
            } else if (*text == "synthetic") {
                options.origin = Provenance::Synthetic;
            } else if (*text == "simulated") {
                options.origin = Provenance::Simulated;
            } else {
                return fail(ErrorCode::InvalidArgument, std::format("unknown origin '{}'", *text));
            }
            originGiven = true;
        } else if (argument == "--window") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto separator = text->find(':');
            double low = 0.0;
            double high = 0.0;
            const bool parsed = separator != std::string_view::npos && separator > 0 && separator + 1 < text->size() &&
                                std::from_chars(text->data(), text->data() + separator, low).ptr == text->data() + separator &&
                                std::from_chars(text->data() + separator + 1, text->data() + text->size(), high).ptr ==
                                    text->data() + text->size();
            if (!parsed || !(low < high)) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a window such as -160:240", *text));
            }
            options.window = std::pair{low, high};
        } else if (argument == "--drift") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto drift = driftNamed(*text);
            if (!drift) { return std::unexpected(drift.error()); }
            options.drift = *drift;
            driftGiven = true;
        } else if (argument == "--go-on-unseen") {
            options.goOnUnseen = true;
        } else if (argument == "--out-of-plane") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto drift = outOfPlaneNamed(*text);
            if (!drift) { return std::unexpected(drift.error()); }
            options.outOfPlane = *drift;
        } else if (argument == "--probe-sweep") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto separator = text->find(':');
            double millimetres = 0.0;
            double seconds = 0.0;
            const bool parsed = separator != std::string_view::npos && separator > 0 && separator + 1 < text->size() &&
                                std::from_chars(text->data(), text->data() + separator, millimetres).ptr == text->data() + separator &&
                                std::from_chars(text->data() + separator + 1, text->data() + text->size(), seconds).ptr ==
                                    text->data() + text->size();
            if (!parsed || !(millimetres >= 0.0) || !(millimetres <= 1000.0) || !(seconds > 0.0) || !std::isfinite(seconds)) {
                return fail(ErrorCode::InvalidArgument,
                            std::format("'{}' is not a motion such as 5:4 (millimetres to each side, then seconds)", *text));
            }
            options.probeSweep = std::pair{millimetres / 1000.0, seconds};
        } else if (argument == "--robot") {
            options.robot = true;
        } else if (argument == "--anticipate") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto frames = parseInteger<std::uint32_t>(*text);
            if (!frames || *frames == 0 || *frames > 30) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a number of frames between 1 and 30", *text));
            }
            options.anticipate = *frames;
        } else if (argument == "--command-delay") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto frames = parseInteger<std::uint32_t>(*text);
            if (!frames || *frames == 0 || *frames > 30) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a number of frames between 1 and 30", *text));
            }
            options.commandDelay = *frames;
        } else if (argument == "--anticipate-by") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto by = anticipationNamed(*text);
            if (!by) { return std::unexpected(by.error()); }
            options.anticipateBy = *by;
        } else if (argument == "--guide") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (*text == "predicted") {
                options.guide = GuideKind::Predicted;
            } else if (*text == "observed") {
                options.guide = GuideKind::Observed;
            } else if (*text == "none") {
                options.guide = GuideKind::None;
            } else {
                return fail(ErrorCode::InvalidArgument, std::format("unknown guide '{}'", *text));
            }
            guideGiven = true;
        } else if (argument == "--backend") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (*text == "fastest") {
                options.backend = BackendKind::Fastest;
            } else if (const auto named = backendNamed(*text)) {
                options.backend = *named;
            } else {
                return fail(ErrorCode::InvalidArgument, std::format("unknown backend '{}'", *text));
            }
        } else if (argument == "--bricks") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            std::array<BackendKind, 3> bricks{};
            std::size_t brick = 0;
            std::size_t at = 0;
            bool named = true;
            while (named && brick < bricks.size()) {
                const std::size_t end = std::min(text->find(':', at), text->size());
                const auto backend = backendNamed(text->substr(at, end - at));
                named = backend.has_value() && (end == text->size()) == (brick + 1 == bricks.size());
                bricks[brick++] = backend.value_or(BackendKind::Reference);
                at = std::min(end + 1, text->size());
            }
            if (!named) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not three backends among reference, avx2, vulkan, half and vulkan-half, separated by colons: of the encoder, the predictor and the decoder", *text));
            }
            options.bricks = bricks;
        } else if (argument == "--lane") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (*text == "mapping") {
                options.lane = LaneKind::Mapping;
            } else if (*text == "direct") {
                options.lane = LaneKind::Direct;
            } else {
                return fail(ErrorCode::InvalidArgument, std::format("unknown lane '{}'", *text));
            }
            laneGiven = true;
        } else if (argument == "--adapter") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto adapter = parseInteger<std::size_t>(*text);
            if (!adapter) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not the number of an accelerator", *text));
            }
            options.adapter = *adapter;
        } else if (argument == "--weights") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            options.weights = *text;
        } else if (argument == "--record" || argument == "--record-as") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (text->empty()) {
                return fail(ErrorCode::InvalidArgument, std::format("{} needs the name of a file", argument));
            }
            (argument == "--record" ? options.record : options.recordAs) = *text;
        } else if (argument == "--frames") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto frames = parseInteger<std::uint64_t>(*text);
            if (!frames) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a number of frames", *text));
            }
            options.frames = *frames;
        } else if (argument == "--close-after") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto seconds = parseInteger<std::uint64_t>(*text);
            if (!seconds || *seconds == 0 || *seconds > 86400) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a number of seconds between 1 and 86400", *text));
            }
            options.closeAfter = *seconds;
        } else if (argument == "--measure-again") {
            options.measureAgain = true;
        } else if (argument == "--train" || argument == "--train-validation" || argument == "--train-output") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            if (argument == "--train") {
                options.trainOn.emplace_back(*text);
            } else {
                (argument == "--train-validation" ? options.trainValidation : options.trainOutput) = *text;
            }
        } else if (argument == "--train-steps" || argument == "--train-ahead") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto number = parseInteger<std::uint64_t>(*text);
            if (!number || *number == 0 || (argument == "--train-ahead" && *number > 16)) {
                return fail(ErrorCode::InvalidArgument,
                            std::format("'{}' is not {}", *text, argument == "--train-ahead" ? "a number of frames ahead between 1 and 16" : "a number of steps of 1 at least"));
            }
            if (argument == "--train-steps") {
                options.trainSteps = *number;
            } else {
                options.trainAhead = static_cast<std::size_t>(*number);
            }
            trainingTuned = true;
        } else if (argument == "--train-actions") {
            options.trainActions = true;
            trainingTuned = true;
        } else if (argument == "--train-choose-on") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            options.trainChooseOn.emplace_back(*text);
            trainingTuned = true;
        } else if (argument == "--train-loop") {
            options.trainLoop = true;
            trainingTuned = true;
        } else if (argument == "--train-candidates") {
            options.trainCandidates = true;
            trainingTuned = true;
        } else if (argument == "--pulsation") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            double fraction = 0.0;
            const auto [end, error] = std::from_chars(text->data(), text->data() + text->size(), fraction);
            if (error != std::errc{} || end != text->data() + text->size() || !(fraction >= 0.0) || fraction > 0.5) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a pulsation between 0 and 0.5", *text));
            }
            options.pulsation = fraction;
            pulsationGiven = true;
        } else if (argument == "--scene") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto scene = parseInteger<std::uint64_t>(*text);
            if (!scene) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not the number of a scene", *text));
            }
            options.scene = *scene;
        } else if (argument == "--second-cavity") {
            options.cavities = 2;
        } else if (argument == "--second-pulsates") {
            options.secondPulsates = true;
        } else if (argument == "--cavities") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto cavities = parseInteger<std::size_t>(*text);
            if (!cavities || *cavities < 1 || *cavities > mostCavitiesAsked) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a number of cavities, from 1 to {}", *text, mostCavitiesAsked));
            }
            options.cavities = *cavities;
        } else if (argument == "--seed") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto seed = parseInteger<std::uint64_t>(*text);
            if (!seed) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a seed", *text));
            }
            options.seed = *seed;
        } else if (argument == "--size") {
            const auto text = value();
            if (!text) { return std::unexpected(text.error()); }
            const auto separator = text->find('x');
            const auto width = parseInteger<std::uint32_t>(text->substr(0, separator));
            const auto height = separator == std::string_view::npos
                                    ? std::nullopt
                                    : parseInteger<std::uint32_t>(text->substr(separator + 1));
            if (!width || !height || !FrameGeometry{*width, *height}.valid()) {
                return fail(ErrorCode::InvalidArgument,
                            std::format("'{}' is not a size such as 128x128 (sides from 1 to {})", *text,
                                        FrameGeometry::maxSide));
            }
            options.geometry = FrameGeometry{*width, *height};
        } else {
            return fail(ErrorCode::InvalidArgument, std::format("unknown option '{}'", argument));
        }
    }
    if (options.source == SourceKind::Replay && options.input.empty()) {
        return fail(ErrorCode::InvalidArgument, "--source replay needs --input FILE");
    }
    if (options.source == SourceKind::Nifti && options.input.empty()) {
        return fail(ErrorCode::InvalidArgument, "--source nifti needs --input FILE");
    }
    if (options.source == SourceKind::Dicom && options.input.empty()) {
        return fail(ErrorCode::InvalidArgument, "--source dicom needs --input FILE or --input FOLDER");
    }
    if (options.source == SourceKind::MetaImage && options.input.empty()) {
        return fail(ErrorCode::InvalidArgument, "--source mha needs --input FILE");
    }
    if (options.source == SourceKind::Png && options.input.empty()) {
        return fail(ErrorCode::InvalidArgument, "--source png needs --input FILE or --input FOLDER");
    }
    if (options.source == SourceKind::Camera && options.input.empty()) {
        return fail(ErrorCode::InvalidArgument, "--source camera needs --input DEVICE, such as /dev/video0: a camera is never opened without being named");
    }
    if (options.source == SourceKind::Camera && !options.saveExperiment.empty()) {
        return fail(ErrorCode::InvalidArgument, "--save-experiment is not used with --source camera: it does not give the same frames twice. Record them with --record, and save the experiment that replays them");
    }
    if (!readsImages(options.source) && (originGiven || options.window)) {
        return fail(ErrorCode::InvalidArgument, "--origin and --window are only used with --source nifti, --source dicom, --source mha or --source png");
    }
    if (!needsModality(options.source) && modalityGiven) {
        return fail(ErrorCode::InvalidArgument, "--modality is only used with --source nifti, --source mha or --source png: other sources state their own");
    }
    if (options.model == ModelKind::Learned && options.weights.empty()) {
        return fail(ErrorCode::InvalidArgument, "--model learned needs --weights FILE");
    }
    if (!options.weights.empty() && options.model != ModelKind::Learned && !options.ui && !options.view) {
        return fail(ErrorCode::InvalidArgument, "--weights is only used with --model learned, with --ui or with --view");
    }
    if (options.backend != BackendKind::Fastest && options.weights.empty() && options.encoderInfo.empty() && options.videoAhead.empty() && options.videoLatents.empty()) {
        return fail(ErrorCode::InvalidArgument, "--backend is only used with a learned model");
    }
    if (options.encoderByParts && options.encoderInfo.empty() && options.videoAhead.empty()) {
        return fail(ErrorCode::InvalidArgument, "--by-parts is used with --encoder-info or --video-ahead: the weights of a session are read whole");
    }
    if (laneGiven && options.weights.empty() && !options.encoderByParts) {
        return fail(ErrorCode::InvalidArgument, "--lane is only used with a learned model");
    }
    if (options.view && options.ui) {
        return fail(ErrorCode::InvalidArgument, "--view and --ui are two interfaces: choose one");
    }
    if ((options.beside || options.detachSource || options.closeAfter != 0 || options.measureAgain) && !options.view) {
        return fail(ErrorCode::InvalidArgument, "--beside, --detach-source, --close-after and --measure-again are only used with --view");
    }
    if (!options.recordAs.empty() && (!options.view || !options.record.empty())) {
        return fail(ErrorCode::InvalidArgument, "--record-as is used with --view, without --record: one records from a control of the window, the other the whole session");
    }
    if (!options.trainOn.empty() && !options.view) {
        return fail(ErrorCode::InvalidArgument, "--train is only used with --view: without a window, worldbolt-train trains");
    }
    if (options.trainOn.empty() && (!options.trainValidation.empty() || !options.trainOutput.empty() || trainingTuned)) {
        return fail(ErrorCode::InvalidArgument, "--train-validation, --train-output, --train-steps, --train-ahead, --train-actions, --train-loop and --train-choose-on are only used with --train");
    }
    if (options.trainLoop && !options.trainChooseOn.empty()) {
        return fail(ErrorCode::InvalidArgument, "--train-choose-on and --train-loop are two rules to choose the weights of a training: give one");
    }
    if (!options.trainOn.empty() && (options.trainValidation.empty() || options.trainOutput.empty())) {
        return fail(ErrorCode::InvalidArgument, "--train needs --train-validation, the recording kept apart, and --train-output, the weights file to write");
    }
    if (options.events && options.ui) {
        return fail(ErrorCode::InvalidArgument, "--events is not used with --ui");
    }
    // A file that is written is not one that is read, nor the other file that is written: it would be emptied.
    const auto same = [](const std::filesystem::path& first, const std::filesystem::path& second) {
        if (first.empty() || second.empty()) {
            return false;
        }
        std::error_code ignored;
        if (std::filesystem::equivalent(first, second, ignored)) {
            return true;
        }
        return std::filesystem::weakly_canonical(std::filesystem::absolute(first, ignored), ignored) ==
               std::filesystem::weakly_canonical(std::filesystem::absolute(second, ignored), ignored);
    };
    for (const auto& [other, what] : {std::pair{&options.input, "--input"}, std::pair{&options.weights, "--weights"}, std::pair{&options.record, "--record"},
                                      std::pair{&options.probeRead, "--probe-read"}, std::pair{&options.weightsInfo, "--weights-info"}}) {
        if (same(options.eventsFile, *other)) {
            return fail(ErrorCode::InvalidArgument, std::format("--events-file and {} name the same file: writing the events would empty it", what));
        }
    }
    if (same(options.record, options.input) || same(options.record, options.weights)) {
        return fail(ErrorCode::InvalidArgument, "--record names a file the run reads: recording would empty it");
    }
    // The input can be a folder, that of a series of images: nothing is written among what it holds.
    for (const auto& [written, what] : {std::pair{&options.eventsFile, "--events-file"}, std::pair{&options.record, "--record"},
                                        std::pair{&options.recordAs, "--record-as"}}) {
        if (isWithin(*written, options.input)) {
            return fail(ErrorCode::InvalidArgument, std::format("{} names a file in the folder --input reads: writing it could empty one of its images", what));
        }
    }
    if (!options.eventsFile.empty() && options.ui) {
        return fail(ErrorCode::InvalidArgument, "--events-file is not used with --ui: the page starts its session again, and its file would be");
    }
    // What a training of the window reads or writes is not the file of the events either.
    for (const std::filesystem::path& read : options.trainOn) {
        if (same(options.eventsFile, read)) {
            return fail(ErrorCode::InvalidArgument, "--events-file and --train name the same file: writing the events would empty it");
        }
    }
    for (const auto& [other, what] : {std::pair{&options.trainValidation, "--train-validation"}, std::pair{&options.trainOutput, "--train-output"}}) {
        if (same(options.eventsFile, *other)) {
            return fail(ErrorCode::InvalidArgument, std::format("--events-file and {} name the same file", what));
        }
    }
    if (options.plan && (options.model != ModelKind::Learned || options.ui)) {
        return fail(ErrorCode::InvalidArgument, "--plan is only used with --model learned, without --ui");
    }
    if (options.bricks) {
        if (options.model != ModelKind::Learned || options.ui) {
            return fail(ErrorCode::InvalidArgument, "--bricks is used with --model learned, and not with --ui");
        }
        for (const std::string_view argument : arguments) {
            if (argument == "--backend" || argument == "--model-plan" || argument == "--plan") {
                return fail(ErrorCode::InvalidArgument, std::format("--bricks says who computes each brick, and is not used with {}", argument));
            }
        }
    }
    if (options.adapter && !computesOnACard(options.backend) && !(options.bricks && std::ranges::any_of(*options.bricks, computesOnACard))) {
        return fail(ErrorCode::InvalidArgument, "--adapter is only used with --backend vulkan or vulkan-half, or with one of them in --bricks");
    }
    if (options.view && options.armWouldGo && options.readArm.empty()) {
        return fail(ErrorCode::InvalidArgument, "--arm-would-go is only used with --view when --read-arm names the arm it is shown for");
    }
    if (options.armProgram.empty() != options.armRecord.empty() || (!options.armProgram.empty() && (!options.view || options.readArm.empty() != options.chooseArm))) {
        return fail(ErrorCode::InvalidArgument, "--arm-program and --arm-record are used together, with --view and either --read-arm or --choose-arm: a real arm is armed by a person, in the window, and what was done is kept");
    }
    if (!options.readArm.empty() && (options.probe || options.graph || !options.encoderInfo.empty() || !options.videoAhead.empty())) {
        return fail(ErrorCode::InvalidArgument, "--read-arm is not used with --probe, --graph, --encoder-info or --video-ahead: they open no window, and the arm would not be read");
    }
    if (!options.view && (!options.readArm.empty() || options.armWouldGo) && arguments.size() != (!options.readArm.empty() && options.armWouldGo ? 4U : 2U)) {
        return fail(ErrorCode::InvalidArgument, "--read-arm DEVICE and --arm-would-go X,Y,Z are used alone, together, or with --view: no session reaches a real arm");
    }
    if (!options.armCamera.empty() && (options.armProgram.empty() || options.cardSide == 0.0)) {
        return fail(ErrorCode::InvalidArgument, "--arm-camera DEVICE is used with --arm-program and --card-side MM: it watches a real arm that the window moves, and the side is what a person measured on the paper");
    }
    if (options.chooseArm && (options.armProgram.empty() || !options.armCamera.empty() || options.cardSide != 0.0 || options.armWouldGo || options.source == SourceKind::Camera)) {
        return fail(ErrorCode::InvalidArgument, "--choose-arm is used with --view, --arm-program and --arm-record, and without --arm-camera, --card-side, --arm-would-go or --source camera: the arm and its camera are chosen in the window");
    }
    if (!options.armCamera.empty() && options.source == SourceKind::Camera) {
        return fail(ErrorCode::InvalidArgument, "--arm-camera is not used with --source camera: the images of a camera go to one or to the other");
    }
    if (const bool seconds = std::ranges::contains(arguments, std::string_view{"--card-seconds"}); !options.measureCard.empty() || (options.cardSide > 0.0 && options.armCamera.empty()) || seconds) {
        if (options.measureCard.empty() || options.cardSide == 0.0 || arguments.size() != (seconds ? 6U : 4U)) {
            return fail(ErrorCode::InvalidArgument, "--measure-card DEVICE and --card-side MM are used together, with --card-seconds N or alone: the side is what a person measured on the paper, and none is supposed");
        }
    }
    if (!options.weightsInfo.empty() && arguments.size() != 2) {
        return fail(ErrorCode::InvalidArgument, "--weights-info FILE is used alone");
    }
    if (options.eventsStep && options.eventsRead.empty()) {
        return fail(ErrorCode::InvalidArgument, "--events-step is only used with --events-read");
    }
    if (!options.eventsRead.empty() && options.view) {
        // The window shows the run beside its session, and does not write over it.
        for (const auto& [written, what] : {std::pair{&options.eventsFile, "--events-file"}, std::pair{&options.record, "--record"}, std::pair{&options.trainOutput, "--train-output"}}) {
            if (same(options.eventsRead, *written)) {
                return fail(ErrorCode::InvalidArgument, std::format("--events-read and {} name the same file: writing it would empty the run it holds", what));
            }
        }
    } else if (!options.eventsRead.empty()) {
        // It tells a run that is over, and starts none.
        for (const std::string_view argument : arguments) {
            if (argument.starts_with("--") && argument != "--events-read" && argument != "--events-step") {
                return fail(ErrorCode::InvalidArgument, std::format("--events-read is used with --events-step only, or in a window (--view), not with {}", argument));
            }
        }
    }
    if (headsGiven && options.encoderInfo.empty()) {
        return fail(ErrorCode::InvalidArgument, "--encoder-heads is only used with --encoder-info");
    }
    if (!options.videoLatents.empty() && !options.view) {
        return fail(ErrorCode::InvalidArgument, "--video-latents is used with --view: without a window, --video-ahead scores what a video model predicts");
    }
    if (options.videoAhead.empty()) {
        for (const std::string_view argument : arguments) {
            if (argument == "--video-clip" && !options.videoLatents.empty()) {
                continue;
            }
            if (argument == "--video-clip" || argument == "--video-clips" || argument == "--video-phase") {
                return fail(ErrorCode::InvalidArgument, std::format("{} is used with --video-ahead{}", argument, argument == "--video-clip" ? " or --video-latents" : ""));
            }
        }
    } else {
        if (options.backend == BackendKind::Fastest) {
            return fail(ErrorCode::InvalidArgument, "--video-ahead is used with --backend: a clip takes seconds, and nothing is measured to choose for it; --encoder-info with --encoder-video measures it");
        }
        constexpr std::array<std::string_view, 22> used{"--video-ahead", "--video-clip", "--video-clips", "--video-phase", "--backend", "--adapter", "--by-parts", "--lane", "--source", "--input", "--modality",
                                                        "--origin", "--window", "--seed", "--size", "--scene", "--second-cavity", "--cavities", "--second-pulsates", "--pulsation", "--probe-sweep", "--probe-period"};
        for (const std::string_view argument : arguments) {
            if (argument.starts_with("--") && !std::ranges::contains(used, argument)) {
                return fail(ErrorCode::InvalidArgument, std::format("--video-ahead runs no session: it is used with a source, a backend and how the weights are read, not with {}", argument));
            }
            if (options.videoPhase && (argument == "--video-clips" || argument == "--seed" || argument == "--probe-sweep")) {
                return fail(ErrorCode::InvalidArgument, std::format("--video-phase says its clips, each of a seed of its own under a probe that stays: it is not used with {}", argument));
            }
        }
        if (options.videoPhase && options.source != SourceKind::Simulated) {
            return fail(ErrorCode::InvalidArgument, "--video-phase is used with --source simulated, which knows the phase of its cavity");
        }
    }
    if (options.encoderVideo) {
        if (options.encoderInfo.empty()) {
            return fail(ErrorCode::InvalidArgument, "--encoder-video is used with --encoder-info");
        }
        for (const std::string_view argument : arguments) {
            if (argument.starts_with("--") && argument != "--encoder-info" && argument != "--encoder-video" && argument != "--encoder-heads" && argument != "--backend" && argument != "--adapter" &&
                argument != "--encoder-split" && argument != "--by-parts" && argument != "--lane") {
                return fail(ErrorCode::InvalidArgument, std::format("no search is made for where to split a video encoder, and it has no plan in a file: --encoder-video is not used with {}", argument));
            }
        }
        if (!headsGiven) {
            options.encoderHeads = 16;
        }
    }
    if (options.encoderPhase) {
        if (options.encoderInfo.empty() || options.backend == BackendKind::Fastest || options.source != SourceKind::Simulated) {
            return fail(ErrorCode::InvalidArgument, "--encoder-phase is used with --encoder-info, with --backend, for nothing is measured to choose one, and with --source simulated, which knows the phase of its cavity");
        }
        constexpr std::array<std::string_view, 14> used{"--encoder-info", "--encoder-phase", "--encoder-heads", "--backend", "--adapter", "--by-parts", "--lane", "--source",
                                                        "--size", "--scene", "--second-cavity", "--cavities", "--second-pulsates", "--pulsation"};
        for (const std::string_view argument : arguments) {
            if (argument.starts_with("--") && !std::ranges::contains(used, argument)) {
                return fail(ErrorCode::InvalidArgument, std::format("--encoder-phase says its clips, each of a seed of its own under a probe that stays: it is not used with {}", argument));
            }
        }
    } else if (!options.encoderInfo.empty()) {
        // It describes an encoder and stops: nothing of a session goes with it.
        for (const std::string_view argument : arguments) {
            if (argument.starts_with("--") && argument != "--encoder-info" && argument != "--encoder-heads" && argument != "--encoder-video" && argument != "--backend" && argument != "--adapter" &&
                argument != "--encoder-split" && argument != "--encoder-within" && argument != "--save-plan" && argument != "--encoder-plan" && argument != "--by-parts" && argument != "--lane") {
                return fail(ErrorCode::InvalidArgument,
                            std::format("--encoder-info is used with --encoder-heads, --encoder-video, --encoder-split, --encoder-within, --save-plan, --encoder-plan, --by-parts, --lane, --backend and --adapter only, not with {}", argument));
            }
        }
    }
    if (!options.savePlan.empty() && !options.encoderWithin && (options.model != ModelKind::Learned || options.ui || options.view || !options.encoderInfo.empty())) {
        return fail(ErrorCode::InvalidArgument, "--save-plan is used with --encoder-within, or with --model learned and neither --ui nor --view: these make the plan it writes");
    }
    if (!options.modelPlan.empty()) {
        if (options.model != ModelKind::Learned) {
            return fail(ErrorCode::InvalidArgument, "--model-plan is used with --model learned");
        }
        for (const std::string_view argument : arguments) {
            if (argument == "--backend" || argument == "--adapter" || argument == "--save-plan") {
                return fail(ErrorCode::InvalidArgument, std::format("--model-plan says who computes the learned model, and is not used with {}", argument));
            }
        }
    }
    if (!options.encoderPlan.empty()) {
        if (options.encoderInfo.empty()) {
            return fail(ErrorCode::InvalidArgument, "--encoder-plan is used with --encoder-info");
        }
        for (const std::string_view argument : arguments) {
            if (argument.starts_with("--") && argument != "--encoder-info" && argument != "--encoder-plan" && argument != "--by-parts" && argument != "--lane") {
                return fail(ErrorCode::InvalidArgument, std::format("--encoder-plan says who computes what, and is not used with {}", argument));
            }
        }
    }
    if (options.encoderSplit && (options.encoderInfo.empty() || options.backend == BackendKind::Fastest)) {
        return fail(ErrorCode::InvalidArgument, "--encoder-split is used with --encoder-info and --backend: a split is between two backends that are named");
    }
    if (options.encoderWithin && options.encoderSplit) {
        return fail(ErrorCode::InvalidArgument, "--encoder-split and --encoder-within are two ways to share an encoder out: one says where, the other finds it");
    }
    if (options.encoderWithin && (options.encoderInfo.empty() || options.backend == BackendKind::Fastest || options.encoderWithin->second == options.backend)) {
        return fail(ErrorCode::InvalidArgument, "--encoder-within is used with --encoder-info and --backend, and names another backend: what one may not hold goes to the other");
    }
    if (!options.saveExperiment.empty() && (options.ui || options.probe || !options.weightsInfo.empty())) {
        return fail(ErrorCode::InvalidArgument, "--save-experiment is used with a session that runs: not with --ui, --probe or --weights-info");
    }
    for (const auto& [other, what] : {std::pair{&options.input, "--input"}, std::pair{&options.weights, "--weights"}, std::pair{&options.record, "--record"},
                                      std::pair{&options.eventsFile, "--events-file"}, std::pair{&options.experiment, "--experiment"}}) {
        if (same(options.saveExperiment, *other)) {
            return fail(ErrorCode::InvalidArgument, std::format("--save-experiment and {} name the same file", what));
        }
    }
    // An experiment saved in the folder its session reads would change what that folder holds, and no longer run.
    if (isWithin(options.saveExperiment, options.input)) {
        return fail(ErrorCode::InvalidArgument, "--save-experiment names a file in the folder --input reads: the experiment would no longer be that of what it read");
    }
    // The experiment that is run is read, and is not what the run writes.
    for (const auto& [written, what] : {std::pair{&options.record, "--record"}, std::pair{&options.eventsFile, "--events-file"},
                                        std::pair{&options.trainOutput, "--train-output"}}) {
        if (same(options.experiment, *written)) {
            return fail(ErrorCode::InvalidArgument, std::format("--experiment and {} name the same file: writing it would empty the experiment", what));
        }
    }
    if (options.underLoad && !options.probe && !options.view) {
        return fail(ErrorCode::InvalidArgument, "--under-load is only used with --probe or --view: it measures the links of the machine while it computes");
    }
    if (options.probe && options.ui) {
        return fail(ErrorCode::InvalidArgument, "--probe and --ui cannot be used together");
    }
    if (options.noBrowser && !options.ui) {
        return fail(ErrorCode::InvalidArgument, "--no-browser is only used with --ui");
    }
    if (options.ui && !options.record.empty()) {
        return fail(ErrorCode::InvalidArgument, "--record is not available with --ui");
    }
    if (options.robot && (options.source != SourceKind::Simulated || options.probeSweep || options.ui)) {
        return fail(ErrorCode::InvalidArgument, "--robot is only used with --source simulated, without --probe-sweep and without --ui");
    }
    if ((driftGiven || guideGiven) && !options.robot) {
        return fail(ErrorCode::InvalidArgument, "--guide and --drift are only used with --robot");
    }
    if (options.outOfPlane && (!options.robot || options.cavities > 1)) {
        return fail(ErrorCode::InvalidArgument, "--out-of-plane is only used with --robot, and with one cavity");
    }
    if (options.anticipate != 0 && (!options.robot || options.guide != GuideKind::Predicted)) {
        return fail(ErrorCode::InvalidArgument, "--anticipate is only used with --robot guided by what the model predicts");
    }
    if (options.commandDelay != 0 && (!options.robot || options.guide == GuideKind::None)) {
        return fail(ErrorCode::InvalidArgument, "--command-delay is only used with --robot and a guide: an arm that is not guided is given no command");
    }
    if (options.goOnUnseen && (options.anticipate == 0 || options.anticipateBy != Anticipation::Learns)) {
        return fail(ErrorCode::InvalidArgument, "--go-on-unseen is only used with --anticipate N --anticipate-by learning: another guide does not know how the cavity moves");
    }
    if (options.anticipateBy != Anticipation::GoesOn && options.anticipate == 0) {
        return fail(ErrorCode::InvalidArgument, "--anticipate-by is only used with --anticipate");
    }
    if ((!options.recordings.empty() || !options.experiments.empty()) && !options.view) {
        return fail(ErrorCode::InvalidArgument, "--recordings and --experiments are only used with --view: it is the window that offers what they hold");
    }
    if (options.graph && (options.ui || options.view || options.probe || options.events || !options.record.empty() || !options.eventsFile.empty() || !options.eventsRead.empty() || !options.saveExperiment.empty() ||
                          !options.savePlan.empty() || !options.weightsInfo.empty() || !options.encoderInfo.empty() || !options.videoAhead.empty())) {
        return fail(ErrorCode::InvalidArgument, "--graph runs no frame: it is used with what a session is made of, and nothing that shows, records or saves one");
    }
    if (options.compare && *options.compare == options.model) {
        return fail(ErrorCode::InvalidArgument, "--compare names the model of the session: a predictor compared with itself says nothing");
    }
    if (options.compare && (options.ui || options.probe || !options.weightsInfo.empty() || !options.encoderInfo.empty())) {
        return fail(ErrorCode::InvalidArgument, "--compare is used with a session that runs: not with --ui, --probe, --weights-info or --encoder-info");
    }
    if (options.compare == ModelKind::Shift && options.source != SourceKind::Simulated && options.source != SourceKind::Replay) {
        return fail(ErrorCode::InvalidArgument, "--compare shift is only used with --source simulated or --source replay");
    }
    if (options.model == ModelKind::Shift && ((options.source != SourceKind::Simulated && options.source != SourceKind::Replay) || options.ui)) {
        return fail(ErrorCode::InvalidArgument, "--model shift is only used with --source simulated or --source replay, without --ui");
    }
    if (pulsationGiven && options.source != SourceKind::Simulated) {
        return fail(ErrorCode::InvalidArgument, "--pulsation is only used with --source simulated");
    }
    if (options.scene != 0 && options.source != SourceKind::Simulated) {
        return fail(ErrorCode::InvalidArgument, "--scene is only used with --source simulated");
    }
    if (options.scene != 0 && options.robot) {
        return fail(ErrorCode::InvalidArgument, "--scene is not used with --robot: the arm is guided over the scene of ADR-007, whose cavity is under its resting place");
    }
    for (const std::string_view argument : arguments) {
        if (argument == "--second-cavity" || argument == "--cavities") {
            if (options.source != SourceKind::Simulated) {
                return fail(ErrorCode::InvalidArgument, std::format("{} is only used with --source simulated", argument));
            }
            if (options.robot && options.cavities > 1) {
                return fail(ErrorCode::InvalidArgument, std::format("{} is not used with --robot: the guidance of the arm looks for one cavity, and was never tried with more", argument));
            }
        }
    }
    if (options.secondPulsates && options.cavities < 2) {
        return fail(ErrorCode::InvalidArgument, "--second-pulsates is used with --second-cavity, or with two --cavities or more");
    }
    if (std::ranges::contains(arguments, std::string_view{"--second-cavity"}) && std::ranges::contains(arguments, std::string_view{"--cavities"})) {
        return fail(ErrorCode::InvalidArgument, "--second-cavity and --cavities both say how many cavities the scene has: give one");
    }
    if (options.probeSweep && options.source != SourceKind::Simulated) {
        return fail(ErrorCode::InvalidArgument, "--probe-sweep is only used with --source simulated");
    }
    if (options.source == SourceKind::Simulated && !options.input.empty()) {
        return fail(ErrorCode::InvalidArgument, "--input is only used with --source replay, --source nifti, --source dicom, --source mha or --source png");
    }
    if (options.source == SourceKind::Synthetic && !options.input.empty()) {
        return fail(ErrorCode::InvalidArgument, "--input is only used with --source replay, --source nifti, --source dicom, --source mha or --source png");
    }
    return options;
}

} // namespace worldbolt::app
