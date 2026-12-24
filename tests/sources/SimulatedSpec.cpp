// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/sources
// Role: scenarios for worldbolt.sources.simulated. What the model must give is derived from the
//       physics it claims, not from its code: the statistics of fully developed speckle, the size
//       of a speckle against the size of the pulse, the loss with depth, the echo of each part of
//       the tissue, and an image that follows the probe.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.simulated;

namespace {

using namespace worldbolt;
using speclab::core::Assertions;

/// Tissue without a cavity in view, without loss and without noise: nothing but speckle.
SimulatedUltrasoundConfig uniformTissue() {
    SimulatedUltrasoundConfig config;
    config.geometry = {256, 256};
    config.cavityDepthMetres = 1.0; // a metre under the surface: out of the image
    config.cavityPulsation = 0.0;
    config.wallThicknessMetres = 0.0;
    config.attenuation = 0.0;
    config.noiseDecibels = -200.0;
    return config;
}

std::vector<float> envelopeOf(const SimulatedUltrasoundConfig& config, std::uint64_t index = 0, ProbePose pose = {}) {
    auto envelope = SimulatedUltrasoundSource::renderEnvelope(config, index, pose);
    Assertions::require(envelope.has_value(), "the envelope must be computable: {}", envelope ? "" : envelope.error().message);
    return std::move(*envelope);
}

/// The mean of the envelope over the pixels of a rectangle.
double meanOver(std::span<const float> envelope, std::size_t width, std::size_t x0, std::size_t y0, std::size_t x1, std::size_t y1) {
    double sum = 0.0;
    for (std::size_t y = y0; y < y1; ++y) {
        for (std::size_t x = x0; x < x1; ++x) {
            sum += static_cast<double>(envelope[y * width + x]);
        }
    }
    return sum / static_cast<double>((x1 - x0) * (y1 - y0));
}

/// The lag, in pixels and between two whole lags, at which the autocovariance of the intensity
/// (the envelope squared) falls to half of its value at lag 0, across or in depth.
double halfLagOfIntensity(std::span<const float> envelope, std::size_t width, std::size_t height, bool across) {
    std::vector<double> intensity(envelope.size());
    double mean = 0.0;
    for (std::size_t i = 0; i < envelope.size(); ++i) {
        intensity[i] = static_cast<double>(envelope[i]) * static_cast<double>(envelope[i]);
        mean += intensity[i];
    }
    mean /= static_cast<double>(intensity.size());
    const auto covariance = [&](std::size_t lag) {
        double sum = 0.0;
        std::size_t count = 0;
        for (std::size_t y = 0; y + (across ? 0 : lag) < height; ++y) {
            for (std::size_t x = 0; x + (across ? lag : 0) < width; ++x) {
                const std::size_t other = across ? y * width + x + lag : (y + lag) * width + x;
                sum += (intensity[y * width + x] - mean) * (intensity[other] - mean);
                ++count;
            }
        }
        return sum / static_cast<double>(count);
    };
    const double atZero = covariance(0);
    double before = atZero;
    for (std::size_t lag = 1; lag < 64; ++lag) {
        const double now = covariance(lag);
        if (now <= atZero / 2.0) {
            return static_cast<double>(lag - 1) + (before - atZero / 2.0) / (before - now);
        }
        before = now;
    }
    return 64.0;
}

const speclab::Register describesItself{"The simulated source says what it is and gives the same frames for the same configuration", "sources,unit,determinism", [] {
    return speclab::Test("SRC-SIM-001")
        .Then("its data is simulated ultrasound, any frame can be computed alone, another seed is another tissue, and a bounded stream ends", [] {
            const SimulatedUltrasoundConfig config{.geometry = {64, 48}, .frameCount = 3, .seed = 9};
            auto source = SimulatedUltrasoundSource::create(config);
            Assertions::require(source.has_value(), "the source must be creatable");
            const StreamDescription& stream = (*source)->description();
            Assertions::assertEqual("simulated ultrasound, linear pulse-echo model of a pulsating cavity", stream.name);
            Assertions::assertTrue(stream.geometry == FrameGeometry{64, 48} && stream.modality == Modality::Ultrasound, "ultrasound of 64 x 48");
            Assertions::assertTrue(stream.origin == Provenance::Simulated && stream.provenance == Provenance::Simulated, "simulated data");
            Assertions::assertNear(30.0, stream.framesPerSecond, 1e-12, "30 frames a second");

            std::vector<Frame> frames;
            for (int i = 0; i < 3; ++i) {
                auto frame = (*source)->next();
                Assertions::require(frame.has_value(), "frame {} must be computed", i);
                frames.push_back(std::move(*frame));
            }
            Assertions::assertTrue((*source)->next().error().code == ErrorCode::EndOfStream && (*source)->next().error().code == ErrorCode::EndOfStream,
                                   "the stream ends and stays ended");
            Assertions::assertEqual(2, frames[2].sequence());
            Assertions::assertTrue(frames[1].time() == Timestamp{33'333'333}, "a thirtieth of a second after the first");
            Assertions::assertTrue(std::ranges::all_of(frames[1].pixels(), [](float p) { return p >= 0.0F && p <= 1.0F; }), "intensities in [0, 1]");

            const auto alone = SimulatedUltrasoundSource::render(config, 2);
            Assertions::require(alone.has_value(), "a frame can be computed alone");
            Assertions::assertTrue(std::ranges::equal(alone->pixels(), frames[2].pixels()), "and is the frame of the stream, bit for bit");
            Assertions::assertTrue(!std::ranges::equal(frames[0].pixels(), frames[1].pixels()), "the tissue moves from one frame to the next");
            SimulatedUltrasoundConfig other = config;
            other.seed = 10;
            const auto otherTissue = SimulatedUltrasoundSource::render(other, 2);
            Assertions::require(otherTissue.has_value(), "another seed gives a frame");
            Assertions::assertTrue(!std::ranges::equal(otherTissue->pixels(), frames[2].pixels()), "of another tissue");
        })
        .Execute();
}};

const speclab::Register speckleIsRayleigh{"Uniform tissue gives fully developed speckle", "sources,unit", [] {
    return speclab::Test("SRC-SIM-002")
        .Then("its envelope has the mean of a Rayleigh law, sqrt(pi / 2) in its units, and a mean 1.91 times its deviation", [] {
            // A carrier slow enough for one sample in depth per row: the envelope of a pixel is one sample of it.
            SimulatedUltrasoundConfig config = uniformTissue();
            config.centreFrequencyHertz = 0.6e6;
            Assertions::assertEqual(1, SimulatedUltrasoundSource::samplesPerRow(config));
            const auto envelope = envelopeOf(config);
            double sum = 0.0;
            double squares = 0.0;
            for (const float value : envelope) {
                sum += static_cast<double>(value);
                squares += static_cast<double>(value) * static_cast<double>(value);
            }
            const auto count = static_cast<double>(envelope.size());
            const double mean = sum / count;
            const double deviation = std::sqrt(squares / count - mean * mean);
            std::println("speckle: mean {:.4f} (Rayleigh: 1.2533), mean over deviation {:.4f} (Rayleigh: 1.9131)", mean, mean / deviation);
            // About 800 speckles in the image: the mean is known to 2 % and the ratio to 4 %.
            Assertions::assertNear(std::sqrt(std::numbers::pi / 2.0), mean, 0.05, "the mean of the envelope");
            Assertions::assertNear(1.9131, mean / deviation, 0.12, "the mean over the deviation");
        })
        .Execute();
}};

const speclab::Register speckleHasTheSizeOfThePulse{"A speckle has the size of the pulse", "sources,unit", [] {
    return speclab::Test("SRC-SIM-003")
        .Then("the intensity stays correlated over half the width of the beam across and half the length of the pulse in depth, and both follow the probe", [] {
            // For Gaussian pulses the autocovariance of the intensity is a Gaussian as wide as the
            // pulse itself: it falls to half at a lag of half the width at half maximum.
            SimulatedUltrasoundConfig config = uniformTissue();
            const double columnMetres = config.widthMetres / 256.0;
            const double rowMetres = config.depthMetres / 256.0;
            const double wavelength = config.speedOfSoundMetresPerSecond / config.centreFrequencyHertz;
            const auto check = [&](const SimulatedUltrasoundConfig& probe, std::string_view what) {
                const auto envelope = envelopeOf(probe);
                const double across = halfLagOfIntensity(envelope, 256, 256, true) * columnMetres;
                const double inDepth = halfLagOfIntensity(envelope, 256, 256, false) * rowMetres;
                const double beam = probe.beamWidthMetres / 2.0;
                const double pulse = probe.pulseCycles * wavelength / 2.0 / 2.0;
                std::println("{}: speckle {:.3f} mm across (beam: {:.3f}), {:.3f} mm in depth (pulse: {:.3f})", what, across * 1e3, beam * 1e3,
                             inDepth * 1e3, pulse * 1e3);
                Assertions::assertNear(beam, across, 0.15 * beam, std::format("{}: the size of a speckle across", what));
                // A pixel averages the envelope over its depth, which widens what is short against it.
                Assertions::assertNear(pulse, inDepth, 0.15 * pulse + rowMetres / 2.0, std::format("{}: the size of a speckle in depth", what));
            };
            config.pulseCycles = 4.0;
            check(config, "beam of 1.2 mm, pulse of 4 cycles");
            config.beamWidthMetres = 0.0024;
            config.pulseCycles = 8.0;
            check(config, "beam of 2.4 mm, pulse of 8 cycles");
        })
        .Execute();
}};

const speclab::Register depthTakesItsToll{"The echo weakens with depth as tissue attenuates it, and the depth gain gives it back with the noise", "sources,unit", [] {
    return speclab::Test("SRC-SIM-004")
        .Then("between 1 and 3 cm at 0.5 dB/cm/MHz and 2.5 MHz the echo loses 5 dB; full depth gain restores it and lifts the noise", [] {
            SimulatedUltrasoundConfig config = uniformTissue();
            config.attenuation = 0.5;
            config.depthGain = 0.0;
            // Bands of 16 rows around 1 cm and 3 cm of depth, in an image of 4 cm.
            const auto ratio = [](const SimulatedUltrasoundConfig& tissue) {
                const auto envelope = envelopeOf(tissue);
                return meanOver(envelope, 256, 0, 184, 256, 200) / meanOver(envelope, 256, 0, 56, 256, 72);
            };
            // 1.25 dB per centimetre travelled, 4 cm more there and back: 5 dB, a factor of 0.562.
            const double lost = ratio(config);
            Assertions::assertNear(std::pow(10.0, -5.0 / 20.0), lost, 0.06, "the echo at 3 cm against the echo at 1 cm");
            config.depthGain = 1.0;
            const double restored = ratio(config);
            Assertions::assertNear(1.0, restored, 0.10, "with full depth gain");
            // The same speckle is in both images: between them, only the loss differs, and it is exact.
            Assertions::assertNear(std::pow(10.0, -5.0 / 20.0), lost / restored, 0.005, "what the depth gain gave back");
            // Noise 10 dB under the echo at the surface, amplified with the echo: at 3 cm it is 7.5 dB
            // up and at 1 cm 2.5 dB up, so the two bands hold sqrt(1 + 0.75^2) and sqrt(1 + 0.42^2).
            config.noiseDecibels = -10.0;
            const double noisy = ratio(config);
            std::println("depth: echo ratio {:.3f} (0.562), with gain {:.3f} (1), with noise {:.3f} (1.152)", lost, restored, noisy);
            Assertions::assertNear(std::sqrt(1.0 + 0.5623) / std::sqrt(1.0 + 0.1778), noisy, 0.10, "the noise lifted by the depth gain");
        })
        .Execute();
}};

const speclab::Register tissueAndCavity{"The cavity is dark, its wall bright, and it pulsates with the tissue around it", "sources,unit", [] {
    return speclab::Test("SRC-SIM-005")
        .Then("the cavity returns 30 dB less than tissue and its wall 6 dB more; its area follows the square of its radius; far tissue keeps its speckle", [] {
            SimulatedUltrasoundConfig config;
            config.geometry = {256, 256};
            config.attenuation = 0.0;
            config.noiseDecibels = -200.0;
            config.framesPerSecond = 48.0;
            config.cyclesPerSecond = 1.0; // the radius is largest at frame 12 and smallest at frame 36
            const double pixel = 0.040 / 256.0;
            const auto atRest = envelopeOf(config, 0);
            // The cavity: 8 mm of radius around the centre of the image, 51 pixels. Its middle, and tissue far above it.
            const double tissue = meanOver(atRest, 256, 0, 8, 256, 40);
            const double cavity = meanOver(atRest, 256, 108, 108, 148, 148);
            Assertions::assertNear(std::pow(10.0, -30.0 / 20.0), cavity / tissue, 0.006, "the cavity against the tissue");
            // The wall: from 8 to 10.5 mm. The ring of it between 8.6 and 9.9 mm, away from both of its edges.
            const auto above = [&](double millimetres) { return static_cast<std::size_t>(128.0 - millimetres * 1e-3 / pixel); };
            double wallSum = 0.0;
            std::size_t wallPixels = 0;
            for (std::size_t y = 0; y < 256; ++y) {
                for (std::size_t x = 0; x < 256; ++x) {
                    const double distance = std::hypot((static_cast<double>(x) - 127.5) * pixel, (static_cast<double>(y) + 0.5) * pixel - 0.020);
                    if (distance > 0.0086 && distance < 0.0099) {
                        wallSum += static_cast<double>(atRest[y * 256 + x]);
                        ++wallPixels;
                    }
                }
            }
            const double wall = wallSum / static_cast<double>(wallPixels);
            std::println("tissue {:.3f}, cavity {:.4f} ({:.1f} dB), wall {:.3f} ({:.1f} dB)", tissue, cavity, 20.0 * std::log10(cavity / tissue),
                         wall, 20.0 * std::log10(wall / tissue));
            // About 80 speckles in that ring: its mean is known to 6 %, and three times that is allowed.
            Assertions::assertNear(std::pow(10.0, 6.0 / 20.0), wall / tissue, 0.36, "the wall against the tissue");

            // The area of what is dark, counted in blocks of 4 x 4 pixels whose mean is under a third of the tissue's.
            const auto darkArea = [&](std::uint64_t index) {
                const auto envelope = envelopeOf(config, index);
                std::size_t blocks = 0;
                for (std::size_t y = 0; y < 256; y += 4) {
                    for (std::size_t x = 0; x < 256; x += 4) {
                        blocks += meanOver(envelope, 256, x, y, x + 4, y + 4) < tissue / 3.0 ? std::size_t{1} : std::size_t{0};
                    }
                }
                return static_cast<double>(blocks) * 16.0 * pixel * pixel;
            };
            const double largest = darkArea(12);
            const double smallest = darkArea(36);
            const double expectedLargest = std::numbers::pi * 0.0096 * 0.0096;
            const double expectedSmallest = std::numbers::pi * 0.0064 * 0.0064;
            std::println("dark area {:.1f} mm2 at its largest ({:.1f}), {:.1f} mm2 at its smallest ({:.1f})", largest * 1e6, expectedLargest * 1e6,
                         smallest * 1e6, expectedSmallest * 1e6);
            // The pulse blurs the edge by about its own size: the areas are known to a ring of half a millimetre.
            Assertions::assertNear(expectedLargest, largest, 2.0 * std::numbers::pi * 0.0096 * 0.0006, "the cavity at its largest");
            Assertions::assertNear(expectedSmallest, smallest, 2.0 * std::numbers::pi * 0.0064 * 0.0006, "the cavity at its smallest");

            const auto correlation = [&](std::span<const float> a, std::span<const float> b, std::size_t x0, std::size_t y0, std::size_t x1,
                                         std::size_t y1) {
                const double meanA = meanOver(a, 256, x0, y0, x1, y1);
                const double meanB = meanOver(b, 256, x0, y0, x1, y1);
                double ab = 0.0;
                double aa = 0.0;
                double bb = 0.0;
                for (std::size_t y = y0; y < y1; ++y) {
                    for (std::size_t x = x0; x < x1; ++x) {
                        const double da = static_cast<double>(a[y * 256 + x]) - meanA;
                        const double db = static_cast<double>(b[y * 256 + x]) - meanB;
                        ab += da * db;
                        aa += da * da;
                        bb += db * db;
                    }
                }
                return ab / std::sqrt(aa * bb);
            };
            // Tissue that keeps its area moves by (radius^2 - rest^2) / (2 r) at a distance r of the
            // centre. From one frame to the next the cavity grows by 0.21 mm: a corner of the image,
            // 23 mm away, moves by 0.07 mm, a small part of a speckle, and tissue above the wall by
            // twice as much. From rest to the largest cavity the corner moves by 0.6 mm: a whole speckle.
            const auto next = envelopeOf(config, 1);
            const auto later = envelopeOf(config, 12);
            const double cornerNext = correlation(atRest, next, 0, 0, 48, 48);
            const double wallNext = correlation(atRest, next, 104, above(13.0), 152, above(10.0));
            const double cornerLater = correlation(atRest, later, 0, 0, 48, 48);
            std::println("speckle kept after one frame: {:.3f} in a corner, {:.3f} above the wall; in a corner at the largest cavity: {:.3f}",
                         cornerNext, wallNext, cornerLater);
            Assertions::assertTrue(cornerNext > 0.9, "far tissue has hardly moved after one frame");
            Assertions::assertTrue(wallNext < cornerNext && wallNext > 0.5, "tissue against the cavity has moved more, and is still recognised");
            Assertions::assertTrue(cornerLater < 0.4, "a quarter of a cycle later even far tissue has moved by a speckle");
        })
        .Execute();
}};

/// What is dark in an envelope: its area, and where its middle is, across from the middle of the
/// image and in depth, in metres. Dark is a block of pixels whose mean is under a third of the
/// tissue's, taken along the top of the image. The area is counted in blocks of 4 x 4 pixels, as
/// fine as the pulse. The middle is that of blocks of 8 x 8: a speckle of tissue is dark now and
/// then over a block as small as itself, anywhere in the image, and would pull the middle towards
/// the middle of the image; over a block twice as large it is not.
struct Dark {
    double area{0.0};
    double across{0.0};
    double depth{0.0};
};

Dark darkOf(const SimulatedUltrasoundConfig& config, std::uint64_t index, ProbePose pose = {}) {
    const std::size_t width = config.geometry.width;
    const std::size_t height = config.geometry.height;
    const double pixelAcross = config.widthMetres / static_cast<double>(width);
    const double pixelDeep = config.depthMetres / static_cast<double>(height);
    const auto envelope = envelopeOf(config, index, pose);
    const double tissue = meanOver(envelope, width, 0, 4, width, 16);
    Dark dark;
    std::size_t fine = 0;
    for (std::size_t y = 0; y < height; y += 4) {
        for (std::size_t x = 0; x < width; x += 4) {
            fine += meanOver(envelope, width, x, y, x + 4, y + 4) < tissue / 3.0 ? std::size_t{1} : std::size_t{0};
        }
    }
    dark.area = static_cast<double>(fine) * 16.0 * pixelAcross * pixelDeep;
    std::size_t coarse = 0;
    for (std::size_t y = 0; y < height; y += 8) {
        for (std::size_t x = 0; x < width; x += 8) {
            if (meanOver(envelope, width, x, y, x + 8, y + 8) < tissue / 3.0) {
                ++coarse;
                dark.across += (static_cast<double>(x) + 4.0 - static_cast<double>(width) / 2.0) * pixelAcross;
                dark.depth += (static_cast<double>(y) + 4.0) * pixelDeep;
            }
        }
    }
    Assertions::require(coarse > 0, "something is dark in the image");
    dark.across /= static_cast<double>(coarse);
    dark.depth /= static_cast<double>(coarse);
    return dark;
}

const speclab::Register cavityIsWhereItIsPut{"The cavity is where the scene puts it, and where its cycle puts it", "sources,unit", [] {
    return speclab::Test("SRC-SIM-008")
        .Then("its middle is at the place and the depth it was given, its area is that of its radius at the phase it was given, and a probe moved over it sees it in the middle", [] {
            SimulatedUltrasoundConfig config;
            config.geometry = {256, 256};
            config.attenuation = 0.0;
            config.noiseDecibels = -200.0;
            config.framesPerSecond = 48.0;
            config.cyclesPerSecond = 1.0;
            config.cavityRadiusMetres = 0.006;
            config.cavityLateralMetres = 0.007;
            config.cavityDepthMetres = 0.015;
            // At rest, at the first frame: a disc of 6 mm of radius, 7 mm to the right and 15 mm deep.
            const Dark atRest = darkOf(config, 0);
            std::println("a cavity put 7.0 mm across and 15.0 mm deep, of 6 mm of radius: found {:+.2f} mm across and {:.2f} mm deep, {:.1f} mm2 ({:.1f})",
                         atRest.across * 1e3, atRest.depth * 1e3, atRest.area * 1e6, std::numbers::pi * 36.0);
            // The middle of a disc drawn in blocks of 1.25 mm is known to a fraction of a block.
            Assertions::assertNear(0.007, atRest.across, 0.0003, "the cavity is where it was put across");
            Assertions::assertNear(0.015, atRest.depth, 0.0003, "and in depth");
            Assertions::assertNear(std::numbers::pi * 0.006 * 0.006, atRest.area, 2.0 * std::numbers::pi * 0.006 * 0.0006, "its area is that of its radius");
            // On the other side, it is on the other side: the place is not taken for its size.
            SimulatedUltrasoundConfig mirrored = config;
            mirrored.cavityLateralMetres = -0.007;
            Assertions::assertNear(-0.007, darkOf(mirrored, 0).across, 0.0003, "put to the left, it is to the left");
            // A probe moved over it sees it in the middle of its image.
            const Dark under = darkOf(config, 0, {.lateralMetres = 0.007});
            Assertions::assertNear(0.0, under.across, 0.0003, "a probe moved 7 mm to the right sees the cavity in the middle");
            Assertions::assertNear(atRest.area, under.area, 2.0 * std::numbers::pi * 0.006 * 0.0003, "and as large");

            // The phase: a quarter of a cycle in, the cavity is at its largest at the first frame; three quarters in, at its smallest.
            SimulatedUltrasoundConfig largest = config;
            largest.cyclePhase = 0.25;
            SimulatedUltrasoundConfig smallest = config;
            smallest.cyclePhase = 0.75;
            const double atLargest = darkOf(largest, 0).area;
            const double atSmallest = darkOf(smallest, 0).area;
            std::println("a quarter of a cycle in: {:.1f} mm2 ({:.1f}); three quarters in: {:.1f} mm2 ({:.1f})", atLargest * 1e6,
                         std::numbers::pi * 7.2 * 7.2, atSmallest * 1e6, std::numbers::pi * 4.8 * 4.8);
            Assertions::assertNear(std::numbers::pi * 0.0072 * 0.0072, atLargest, 2.0 * std::numbers::pi * 0.0072 * 0.0006, "a quarter of a cycle in, the cavity is at its largest");
            Assertions::assertNear(std::numbers::pi * 0.0048 * 0.0048, atSmallest, 2.0 * std::numbers::pi * 0.0048 * 0.0006, "three quarters in, at its smallest");
            // A phase is a place in the cycle: a quarter of a cycle in at the first frame is rest, twelve frames later.
            Assertions::assertNear(atLargest, darkOf(config, 12).area, 2.0 * std::numbers::pi * 0.0072 * 0.0003, "the phase moves the cycle and changes nothing else of it");
            Assertions::assertNear(0.0072, cavityRadiusAt(largest, 0.0), 1e-12, "the radius the source uses is the one a reader can ask for");
            Assertions::assertNear(0.006, cavityRadiusAt(config, 0.5), 1e-12, "half a cycle on, the cavity is at rest again");
        })
        .Execute();
}};

const speclab::Register scenesAreDrawn{"A scene is drawn from its number, the same each time, and holds its cavity whole", "sources,unit", [] {
    return speclab::Test("SRC-SIM-009")
        .Then("scene 0 is the scene of today; every other number gives one scene, different from the others, within the ranges stated, that the source accepts", [] {
            const SimulatedUltrasoundConfig base{.geometry = {64, 64}, .frameCount = 3, .seed = 9};
            const SimulatedUltrasoundConfig zero = sceneOf(0, base);
            Assertions::assertTrue(zero.scene == 0 && zero.cavityRadiusMetres == base.cavityRadiusMetres && zero.cavityLateralMetres == 0.0 &&
                                       zero.cyclePhase == 0.0 && zero.centreFrequencyHertz == base.centreFrequencyHertz,
                                   "scene 0 changes nothing");
            auto unchanged = SimulatedUltrasoundSource::create(zero);
            auto asBefore = SimulatedUltrasoundSource::create(base);
            Assertions::require(unchanged.has_value() && asBefore.has_value(), "both sources must be creatable");
            Assertions::assertTrue((*unchanged)->description().name == "simulated ultrasound, linear pulse-echo model of a pulsating cavity" &&
                                       std::ranges::equal((*unchanged)->next()->pixels(), (*asBefore)->next()->pixels()),
                                   "its frames and its name are those of the source without a scene");

            std::set<std::tuple<double, double, double, double>> seen;
            for (std::uint64_t number = 1; number <= 60; ++number) {
                const SimulatedUltrasoundConfig scene = sceneOf(number, base);
                const SimulatedUltrasoundConfig again = sceneOf(number, base);
                Assertions::assertTrue(scene.scene == number && scene.cavityLateralMetres == again.cavityLateralMetres && scene.cyclePhase == again.cyclePhase &&
                                           scene.centreFrequencyHertz == again.centreFrequencyHertz && scene.attenuation == again.attenuation,
                                       "the same number gives the same scene");
                Assertions::assertTrue(scene.geometry == base.geometry && scene.seed == base.seed && scene.frameCount == base.frameCount &&
                                           scene.framesPerSecond == base.framesPerSecond,
                                       "a scene keeps the geometry, the seed and the pace of what it was drawn from");
                Assertions::assertTrue(scene.cavityRadiusMetres >= 0.005 && scene.cavityRadiusMetres <= 0.009 && scene.cavityPulsation >= 0.08 &&
                                           scene.cavityPulsation <= 0.28 && scene.cyclesPerSecond >= 0.8 && scene.cyclesPerSecond <= 1.8 &&
                                           scene.cyclePhase >= 0.0 && scene.cyclePhase <= 1.0 && scene.centreFrequencyHertz >= 2.0e6 &&
                                           scene.centreFrequencyHertz <= 3.5e6 && scene.beamWidthMetres >= 0.0010 && scene.beamWidthMetres <= 0.0018 &&
                                           scene.attenuation >= 0.3 && scene.attenuation <= 0.7,
                                       std::format("scene {} is within the ranges stated", number));
                // The cavity at its largest, with its wall, is whole in the image, 2 mm from its edges at least.
                const double reach = scene.cavityRadiusMetres * (1.0 + scene.cavityPulsation) + scene.wallThicknessMetres;
                Assertions::assertTrue(std::abs(scene.cavityLateralMetres) + reach <= 0.018 + 1e-12 && scene.cavityDepthMetres - reach >= 0.002 - 1e-12 &&
                                           scene.cavityDepthMetres + reach <= 0.038 + 1e-12,
                                       std::format("the cavity of scene {} is whole in the image", number));
                Assertions::assertTrue(keepsItsCavityWhole(scene), "and the source says so of it");
                seen.insert({scene.cavityLateralMetres, scene.cavityDepthMetres, scene.cavityRadiusMetres, scene.centreFrequencyHertz});
                if (number <= 6) {
                    auto source = SimulatedUltrasoundSource::create(scene);
                    Assertions::require(source.has_value(), "scene {} must be a source: {}", number, source ? "" : source.error().message);
                    Assertions::assertTrue((*source)->description().name.ends_with(std::format(", scene {}", number)), "its stream says which scene it is");
                    Assertions::require((*source)->next().has_value(), "and gives frames");
                }
            }
            Assertions::assertEqual(60U, seen.size());
            // The scenes spread over what is stated: among sixty, cavities on both sides, shallow and deep, small and large.
            const auto [leftmost, rightmost] = std::ranges::minmax(seen, {}, [](const auto& scene) { return std::get<0>(scene); });
            const auto [shallowest, deepest] = std::ranges::minmax(seen, {}, [](const auto& scene) { return std::get<1>(scene); });
            Assertions::assertTrue(std::get<0>(leftmost) < -0.004 && std::get<0>(rightmost) > 0.004 && std::get<1>(deepest) - std::get<1>(shallowest) > 0.008,
                                   "the cavities are on both sides, shallow and deep");
            const std::string words = describeScene(sceneOf(3, base));
            Assertions::assertTrue(words.starts_with("3: a cavity of ") && words.contains(" mm across and ") && words.contains(" MHz with a beam of ") &&
                                       words.contains(" dB per cm and per MHz"),
                                   std::format("a scene is said in figures: {}", words));
            Assertions::assertTrue(describeScene(base).starts_with("a cavity of 8.0 mm of radius, +0.0 mm across and 20.0 mm deep"), "and so is the scene of today, without a number");
            // A cavity that leaves the image is said to: to the side, above, below, or by pulsating more than it was drawn for.
            Assertions::assertTrue(keepsItsCavityWhole(base), "the scene of today keeps its cavity whole");
            SimulatedUltrasoundConfig aside = base;
            aside.cavityLateralMetres = 0.011; // 8 mm of radius pulsating by 20 %, a wall of 2.5 mm: 12.1 mm of reach, in 20 mm of half width
            SimulatedUltrasoundConfig above = base;
            above.cavityDepthMetres = 0.012;
            SimulatedUltrasoundConfig swollen = base;
            swollen.cavityLateralMetres = 0.007;
            Assertions::assertTrue(!keepsItsCavityWhole(aside) && !keepsItsCavityWhole(above) && keepsItsCavityWhole(swollen), "to the side and above it does not");
            swollen.cavityPulsation = 0.5;
            Assertions::assertTrue(!keepsItsCavityWhole(swollen), "nor when it pulsates more than its place allows");
            SimulatedUltrasoundConfig lost = base;
            lost.cavityLateralMetres = std::numeric_limits<double>::quiet_NaN();
            Assertions::assertTrue(!SimulatedUltrasoundSource::create(lost).has_value(), "a place that is not a number is refused");
        })
        .Execute();
}};

const speclab::Register followsTheProbe{"What the probe sees depends on where it is", "sources,unit", [] {
    return speclab::Test("SRC-SIM-006")
        .Then("a probe moved by ten columns sees the same tissue ten columns away, and a source follows the motion it is given", [] {
            SimulatedUltrasoundConfig config;
            config.noiseDecibels = -200.0; // the receiver's noise does not follow the tissue
            const double column = config.widthMetres / 128.0;
            const auto here = envelopeOf(config, 5);
            const auto moved = envelopeOf(config, 5, {.lateralMetres = 10.0 * column});
            double largest = 0.0;
            double scale = 0.0;
            for (std::size_t y = 0; y < 128; ++y) {
                for (std::size_t x = 0; x + 10 < 128; ++x) {
                    largest = std::max(largest, std::abs(static_cast<double>(moved[y * 128 + x]) - static_cast<double>(here[y * 128 + x + 10])));
                    scale = std::max(scale, static_cast<double>(here[y * 128 + x + 10]));
                }
            }
            std::println("moved probe: largest difference {:.2e} for envelopes up to {:.2f}", largest, scale);
            Assertions::require(largest < 1e-4 * scale, "the image moved with the probe: largest difference {}", largest);
            Assertions::assertTrue(!std::ranges::equal(here, moved), "and is not the image seen from where it was");

            const auto sweep = std::make_shared<SweepingProbe>(0.005, 2.0);
            Assertions::assertNear(0.005, sweep->poseAt(15, 0.5).lateralMetres, 1e-12, "a quarter of a period: as far as it goes");
            Assertions::assertNear(0.0, sweep->poseAt(30, 1.0).lateralMetres, 1e-12, "half a period: back over the cavity");
            Assertions::assertTrue(SweepingProbe{0.005, 0.0}.poseAt(3, 0.1) == ProbePose{}, "a sweep without a period does not move");
            config.frameCount = 16;
            auto swept = SimulatedUltrasoundSource::create(config, sweep);
            auto still = SimulatedUltrasoundSource::create(config);
            Assertions::require(swept.has_value() && still.has_value(), "both sources must be creatable");
            Assertions::assertTrue((*still)->poseAt(15) == ProbePose{}, "without a motion the probe stays over the cavity");
            Assertions::assertNear(0.005, (*swept)->poseAt(15).lateralMetres, 1e-12, "with one, it is where the motion says");
            std::optional<Frame> last;
            for (int i = 0; i < 16; ++i) {
                auto frame = (*swept)->next();
                Assertions::require(frame.has_value(), "frame {} must be computed", i);
                last = std::move(*frame);
            }
            const auto expected = SimulatedUltrasoundSource::render(config, 15, {.lateralMetres = 0.005});
            const auto unmoved = SimulatedUltrasoundSource::render(config, 15);
            Assertions::require(expected.has_value() && unmoved.has_value(), "the frames to compare with must be computed");
            Assertions::assertTrue(std::ranges::equal(last->pixels(), expected->pixels()), "frame 15 is the tissue seen 5 mm to the side");
            Assertions::assertTrue(!std::ranges::equal(last->pixels(), unmoved->pixels()), "not the tissue seen from above the cavity");
        })
        .Execute();
}};

const speclab::Register refusesWhatMeansNothing{"A configuration the model cannot honour is refused", "sources,robustness", [] {
    return speclab::Test("SRC-SIM-007")
        .Then("sizes, a probe or a tissue that are not usable, and a carrier too fast for the image, are InvalidArgument with the reason", [] {
            const auto refused = [](auto change, std::string_view what) {
                SimulatedUltrasoundConfig config;
                change(config);
                const auto source = SimulatedUltrasoundSource::create(config);
                Assertions::require(!source.has_value() && source.error().code == ErrorCode::InvalidArgument && !source.error().message.empty(),
                                    "{} must be refused", what);
                Assertions::assertTrue(!SimulatedUltrasoundSource::render(config, 0).has_value(), "and no frame of it can be computed");
            };
            refused([](SimulatedUltrasoundConfig& c) { c.geometry = {0, 128}; }, "an image without columns");
            refused([](SimulatedUltrasoundConfig& c) { c.widthMetres = 0.0; }, "no width");
            refused([](SimulatedUltrasoundConfig& c) { c.depthMetres = -0.04; }, "a negative depth");
            refused([](SimulatedUltrasoundConfig& c) { c.framesPerSecond = 0.0; }, "no frame rate");
            refused([](SimulatedUltrasoundConfig& c) { c.centreFrequencyHertz = std::numeric_limits<double>::quiet_NaN(); }, "a frequency that is not a number");
            refused([](SimulatedUltrasoundConfig& c) { c.pulseCycles = 0.0; }, "a pulse without length");
            refused([](SimulatedUltrasoundConfig& c) { c.beamWidthMetres = 0.0; }, "a beam without width");
            refused([](SimulatedUltrasoundConfig& c) { c.beamWidthMetres = 0.2; }, "a beam wider than 256 columns");
            refused([](SimulatedUltrasoundConfig& c) { c.attenuation = -1.0; }, "tissue that amplifies");
            refused([](SimulatedUltrasoundConfig& c) { c.depthGain = 1.5; }, "a depth gain beyond the loss");
            refused([](SimulatedUltrasoundConfig& c) { c.dynamicRangeDecibels = 0.0; }, "a display without range");
            refused([](SimulatedUltrasoundConfig& c) { c.cavityRadiusMetres = 0.0; }, "a cavity without radius");
            refused([](SimulatedUltrasoundConfig& c) { c.cavityPulsation = 1.0; }, "a cavity that closes");
            refused([](SimulatedUltrasoundConfig& c) { c.wallThicknessMetres = -0.001; }, "a wall of negative thickness");

            // 10 MHz in 128 rows of 4 cm is 17 samples per row; 40 MHz would be 65.
            SimulatedUltrasoundConfig fast;
            fast.centreFrequencyHertz = 10e6;
            Assertions::assertEqual(17, SimulatedUltrasoundSource::samplesPerRow(fast));
            Assertions::assertTrue(SimulatedUltrasoundSource::create(fast).has_value(), "10 MHz is computed");
            fast.centreFrequencyHertz = 40e6;
            const auto tooFast = SimulatedUltrasoundSource::create(fast);
            Assertions::require(!tooFast.has_value() && tooFast.error().message.contains("65 samples"), "40 MHz is refused with the count: {}",
                                tooFast ? "" : tooFast.error().message);
        })
        .Execute();
}};

} // namespace
