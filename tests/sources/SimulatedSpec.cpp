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

/// What the envelopes of many tissues amount to: a quarter of a million pixels, whatever the size of an image.
struct Statistics {
    double mean{0.0};       ///< Of the envelope.
    double square{0.0};     ///< The mean of its square, the intensity.
    double second{0.0};     ///< The mean of the square of the intensity, over the square of its mean.
    double third{0.0};      ///< The same of its cube.
    double decibels{0.0};   ///< The deviation of the envelope in decibels, which is what a display shows.
    double farthest{0.0};   ///< The largest distance between its distribution and a Rayleigh law of the same intensity.
};

Statistics statisticsOf(SimulatedUltrasoundConfig config) {
    const std::uint64_t tissues = 262144U / config.geometry.pixelCount();
    std::vector<double> values;
    for (std::uint64_t seed = 1; seed <= tissues; ++seed) {
        config.seed = seed;
        for (const float value : envelopeOf(config)) {
            values.push_back(static_cast<double>(value));
        }
    }
    const auto count = static_cast<double>(values.size());
    const auto meanOf = [&](auto&& what) { return std::ranges::fold_left(values, 0.0, [&](double sum, double value) { return sum + what(value); }) / count; };
    Statistics found;
    found.mean = meanOf([](double value) { return value; });
    found.square = meanOf([](double value) { return value * value; });
    found.second = meanOf([](double value) { return std::pow(value, 4); }) / (found.square * found.square);
    found.third = meanOf([](double value) { return std::pow(value, 6); }) / std::pow(found.square, 3);
    const auto shown = [](double value) { return 20.0 * std::log10(value); };
    const double middle = meanOf(shown);
    found.decibels = std::sqrt(meanOf([&](double value) { return (shown(value) - middle) * (shown(value) - middle); }));
    std::ranges::sort(values);
    for (std::size_t i = 0; i < values.size(); ++i) {
        found.farthest = std::max(found.farthest, std::abs((static_cast<double>(i) + 0.5) / count - (1.0 - std::exp(-values[i] * values[i] / found.square))));
    }
    return found;
}

/// The mean of the square of a pixel, in units where each quadrature of the echo has a variance of 1: the pixel is the mean of
/// `samples` values of the envelope over the height of a row. For two values of a Rayleigh envelope whose echoes have a
/// correlation r, the mean of their product is pi / 2 times the hypergeometric function 2F1(-1/2, -1/2; 1; r^2), and the
/// echoes of a Gaussian pulse of deviation s, a distance d apart, have a correlation exp(-d^2 / (4 s^2)).
double squareOfAPixel(double rowMetres, std::size_t samples, double pulseDeviationMetres) {
    double sum = 0.0;
    for (std::size_t a = 0; a < samples; ++a) {
        for (std::size_t b = 0; b < samples; ++b) {
            const double apart = (static_cast<double>(a) - static_cast<double>(b)) * rowMetres / static_cast<double>(samples);
            const double r = std::exp(-apart * apart / (4.0 * pulseDeviationMetres * pulseDeviationMetres));
            double term = 1.0;
            double series = 1.0;
            for (int n = 0; n < 400; ++n) {
                term *= (n - 0.5) * (n - 0.5) / ((n + 1.0) * (n + 1.0)) * r * r;
                series += term;
            }
            sum += std::numbers::pi / 2.0 * series;
        }
    }
    return sum / static_cast<double>(samples * samples);
}

const speclab::Register speckleHasItsWholeLaw{"The values of speckle follow the law of fully developed speckle, and those of a pixel that averages it the law of its average", "sources,unit", [] {
    return speclab::Test("SRC-SIM-013")
        .Then("with one sample a pixel the envelope is distributed as Rayleigh has it, its intensity has the moments of an exponential law, and in decibels it spreads by 5.57; at the frequency of the source a pixel averages several, and its contrast is the one computed for that average, at each size of image", [] {
            SimulatedUltrasoundConfig single = uniformTissue();
            single.geometry = {128, 128};
            single.centreFrequencyHertz = 0.6e6;
            Assertions::assertEqual(1, SimulatedUltrasoundSource::samplesPerRow(single));
            const Statistics law = statisticsOf(single);
            std::println("one sample a pixel: distribution within {:.4f} of Rayleigh; intensity: second moment {:.3f} (2), third {:.2f} (6); {:.2f} dB of deviation (5.57)", law.farthest, law.second,
                         law.third, law.decibels);
            // Of the order of 3,000 speckles: a distribution is known to 0.02 or so, and moments to a few per cent.
            Assertions::require(law.farthest < 0.02, "the distribution is that of Rayleigh within 0.02: {}", law.farthest);
            Assertions::assertNear(2.0, law.second, 0.1, "the second moment of the intensity");
            Assertions::assertNear(6.0, law.third, 0.7, "the third moment of the intensity");
            Assertions::assertNear(10.0 / std::numbers::ln10 * std::numbers::pi / std::sqrt(6.0), law.decibels, 0.2, "the deviation in decibels");

            double before = 0.0;
            for (const std::uint32_t size : {32U, 64U, 128U, 256U}) {
                SimulatedUltrasoundConfig config = uniformTissue();
                config.geometry = {size, size};
                const std::size_t samples = SimulatedUltrasoundSource::samplesPerRow(config);
                const Statistics found = statisticsOf(config);
                const double pulse = config.pulseCycles * config.speedOfSoundMetresPerSecond / config.centreFrequencyHertz / 2.0 / 2.3548200450309493;
                const double expected = squareOfAPixel(config.depthMetres / size, samples, pulse);
                const double ratio = found.mean / std::sqrt(found.square - found.mean * found.mean);
                const double expectedRatio = std::sqrt(std::numbers::pi / 2.0) / std::sqrt(expected - std::numbers::pi / 2.0);
                std::println("{} x {}, {} samples a pixel: mean over deviation {:.3f} ({:.3f} computed, 1.913 without an average); {:.2f} dB of deviation; {:.3f} from Rayleigh", size, size, samples,
                             ratio, expectedRatio, found.decibels, found.farthest);
                Assertions::assertNear(std::sqrt(std::numbers::pi / 2.0), found.mean, 0.02, "averaging leaves the mean as it is");
                Assertions::assertNear(expectedRatio, ratio, 0.05 * expectedRatio, "the contrast is that of the average");
                Assertions::assertTrue(before == 0.0 || ratio < before, "the finer the rows, the nearer to fully developed speckle");
                before = ratio;
            }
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

/// What is dark in a part of the image, given in metres across from its middle and in depth: its
/// area and where its middle is, from blocks of four pixels by four.
Dark darkIn(const SimulatedUltrasoundConfig& config, std::uint64_t index, double left, double right, double top, double bottom) {
    const std::size_t width = config.geometry.width;
    const std::size_t height = config.geometry.height;
    const double pixelAcross = config.widthMetres / static_cast<double>(width);
    const double pixelDeep = config.depthMetres / static_cast<double>(height);
    const auto envelope = envelopeOf(config, index);
    const double tissue = meanOver(envelope, width, 0, 4, width, 16);
    const auto column = [&](double metres) { return static_cast<std::size_t>(std::clamp(metres / pixelAcross + static_cast<double>(width) / 2.0, 0.0, static_cast<double>(width - 4))) / 4 * 4; };
    const auto row = [&](double metres) { return static_cast<std::size_t>(std::clamp(metres / pixelDeep, 0.0, static_cast<double>(height - 4))) / 4 * 4; };
    Dark dark;
    std::size_t blocks = 0;
    for (std::size_t y = row(top); y < row(bottom); y += 4) {
        for (std::size_t x = column(left); x < column(right); x += 4) {
            if (meanOver(envelope, width, x, y, x + 4, y + 4) < tissue / 3.0) {
                ++blocks;
                dark.across += (static_cast<double>(x) + 2.0 - static_cast<double>(width) / 2.0) * pixelAcross;
                dark.depth += (static_cast<double>(y) + 2.0) * pixelDeep;
            }
        }
    }
    Assertions::require(blocks > 0, "something is dark in that part of the image");
    dark.area = static_cast<double>(blocks) * 16.0 * pixelAcross * pixelDeep;
    dark.across /= static_cast<double>(blocks);
    dark.depth /= static_cast<double>(blocks);
    return dark;
}

const speclab::Register secondCavityIsCarried{"A second cavity does not pulsate, and the tissue carries it as the first does", "sources,unit", [] {
    return speclab::Test("SRC-SIM-010")
        .Then("its middle is where tissue that keeps its area puts it at each end of the cycle of the first, it keeps its own area while the first's nearly triples, its wall is bright, and a second cavity that would be in the first is refused", [] {
            SimulatedUltrasoundConfig config;
            config.geometry = {256, 256};
            config.attenuation = 0.0;
            config.noiseDecibels = -200.0;
            config.framesPerSecond = 48.0;
            config.cyclesPerSecond = 1.0;
            config.cavityRadiusMetres = 0.006;
            config.cavityPulsation = 0.25;
            config.cavityLateralMetres = -0.006;
            config.cavityDepthMetres = 0.020;
            // 4 mm of radius, 16 mm to the right of the first at rest, at the same depth.
            config.others = {{.radiusMetres = 0.004, .lateralMetres = 0.010, .depthMetres = 0.020}};
            // What the physics predicts, by hand: tissue keeps its area, so a point 16 mm from the middle of the first at
            // rest is at sqrt(16^2 - 6^2 + R^2) mm of it when its radius is R. R = 7.5 mm at its largest: 16.62 mm.
            // R = 4.5 mm at its smallest: 15.50 mm. The second is then 10.62 mm and 9.50 mm across, and never moves in depth.
            SimulatedUltrasoundConfig largest = config;
            largest.cyclePhase = 0.25;
            SimulatedUltrasoundConfig smallest = config;
            smallest.cyclePhase = 0.75;
            // What is dark in a part of the image, as the mean over eight grains of the tissue: the ragged edge of a dark
            // region in speckle moves its middle by a fraction of a millimetre from one grain to the next.
            const auto over = [&](SimulatedUltrasoundConfig of, double left, double right, double top, double bottom) {
                Dark mean;
                for (std::uint64_t seed = 1; seed <= 8; ++seed) {
                    of.seed = seed;
                    const Dark one = darkIn(of, 0, left, right, top, bottom);
                    mean.area += one.area / 8.0;
                    mean.across += one.across / 8.0;
                    mean.depth += one.depth / 8.0;
                }
                return mean;
            };
            // The part of the image the second is in, away from the first: from 3 mm across to the right edge.
            const auto second = [&](const SimulatedUltrasoundConfig& of) { return over(of, 0.003, 0.020, 0.010, 0.030); };
            const auto first = [&](const SimulatedUltrasoundConfig& of) { return over(of, -0.020, 0.002, 0.008, 0.032); };
            const Dark atRest = second(config);
            const Dark pushed = second(largest);
            const Dark drawn = second(smallest);
            std::println("a second cavity 10.0 mm across at rest, of 4 mm of radius ({:.1f} mm2): found {:+.2f} mm at rest, {:+.2f} mm with the first at its largest (10.62), "
                         "{:+.2f} mm at its smallest (9.50); areas {:.1f}, {:.1f} and {:.1f} mm2, while the first has {:.1f} and {:.1f} mm2",
                         std::numbers::pi * 16.0, atRest.across * 1e3, pushed.across * 1e3, drawn.across * 1e3, atRest.area * 1e6, pushed.area * 1e6, drawn.area * 1e6,
                         first(largest).area * 1e6, first(smallest).area * 1e6);
            Assertions::assertNear(0.010, atRest.across, 0.0003, "at rest the second cavity is where it was put");
            Assertions::assertNear(0.01062, pushed.across, 0.0003, "the first at its largest pushes it 0.62 mm further");
            Assertions::assertNear(0.00950, drawn.across, 0.0003, "the first at its smallest draws it 0.50 mm nearer");
            for (const Dark& found : {atRest, pushed, drawn}) {
                Assertions::assertNear(0.020, found.depth, 0.0003, "it stays at its depth: the first is beside it");
            }
            Assertions::assertTrue(pushed.across - drawn.across > 0.0008, "from one end of the cycle to the other it moves by more than what locating it can miss");
            // It does not pulsate: tissue that keeps its area keeps the area of a hole in it.
            const double disc = std::numbers::pi * 0.004 * 0.004;
            for (const Dark& found : {atRest, pushed, drawn}) {
                Assertions::assertNear(disc, found.area, 2.0 * std::numbers::pi * 0.004 * 0.0006, "its area is that of its radius, at every instant");
            }
            Assertions::assertTrue(std::abs(pushed.area - drawn.area) < 0.2 * disc && first(largest).area > 2.2 * first(smallest).area,
                                   "it keeps its area from one end of the cycle to the other, while the first's nearly triples: 7.5^2 / 4.5^2 = 2.8");
            // The way the source carries a point is the one a reader can ask for, and is this one.
            const auto [across, depth] = carried(largest, 0.0, 0.010, 0.020);
            Assertions::assertTrue(std::abs(across - 0.0106208) < 1e-6 && std::abs(depth - 0.020) < 1e-12, "a point 16 mm from the first is carried to 16.62 mm of it");
            const auto [inside, insideDepth] = carried(largest, 0.0, -0.005, 0.020);
            Assertions::assertTrue(inside == -0.005 && insideDepth == 0.020, "a point inside the first cavity at rest is not tissue, and is not carried");

            // Its wall is bright, as the first's: 6 dB, twice the echo of the tissue, over 2.5 mm around it.
            {
                const auto envelope = envelopeOf(config, 0);
                const double pixel = config.widthMetres / 256.0;
                double wall = 0.0;
                double far = 0.0;
                std::size_t inWall = 0;
                std::size_t inTissue = 0;
                for (std::size_t y = 0; y < 256; ++y) {
                    for (std::size_t x = 0; x < 256; ++x) {
                        const double fromSecond = std::hypot((static_cast<double>(x) + 0.5 - 128.0) * pixel - 0.010, (static_cast<double>(y) + 0.5) * pixel - 0.020);
                        if (fromSecond > 0.0048 && fromSecond < 0.0058) {
                            wall += static_cast<double>(envelope[y * 256 + x]);
                            ++inWall;
                        } else if (fromSecond > 0.0075 && fromSecond < 0.0095 && static_cast<double>(x) > 150.0) {
                            far += static_cast<double>(envelope[y * 256 + x]);
                            ++inTissue;
                        }
                    }
                }
                const double ratio = (wall / static_cast<double>(inWall)) / (far / static_cast<double>(inTissue));
                std::println("the wall of the second cavity against the tissue beyond it: {:.2f} times its echo (2.00 for 6 dB)", ratio);
                Assertions::assertTrue(ratio > 1.5 && ratio < 2.5, "the wall of the second cavity is brighter than the tissue, by about what 6 dB are");
            }

            // Without a second cavity, nothing is dark where it was.
            SimulatedUltrasoundConfig alone = config;
            alone.others.clear();
            const auto envelope = envelopeOf(alone, 0);
            const double tissue = meanOver(envelope, 256, 0, 4, 256, 16);
            Assertions::assertTrue(meanOver(envelope, 256, 180, 116, 204, 140) > 0.6 * tissue, "a scene without a second cavity has tissue there");

            // A second cavity in the first, or in its wall, is not a scene.
            SimulatedUltrasoundConfig inside2 = config;
            inside2.others[0].lateralMetres = 0.006; // 12 mm from the first: 6 + 4 + 2 x 2.5 = 15 mm are needed
            const auto refused = SimulatedUltrasoundSource::create(inside2);
            Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument && refused.error().message.contains("they would be in each other"),
                                "two cavities that would be in each other are refused");
            SimulatedUltrasoundConfig negative = config;
            negative.others[0].radiusMetres = -0.004;
            Assertions::assertTrue(!SimulatedUltrasoundSource::create(negative).has_value(), "and so is a radius that is none");

            // A scene is given a second cavity from its number: the same each time, whole in the field of view, clear of the first.
            std::array<std::size_t, mostCavities + 1> given{};
            for (std::uint64_t number = 1; number <= 200; ++number) {
                const SimulatedUltrasoundConfig scene = withCavities(sceneOf(number), mostCavities);
                Assertions::require(scene.others == withCavities(sceneOf(number), mostCavities).others, "the cavities of scene {} are the same each time", number);
                ++given[scene.others.size() + 1];
                const SimulatedUltrasoundConfig two = withCavities(sceneOf(number), 2);
                Assertions::require(two.others.size() == std::min<std::size_t>(1, scene.others.size()) && (two.others.empty() || two.others[0] == scene.others[0]),
                                    "the second cavity of scene {} is the same whether there is a third or not", number);
                for (std::size_t i = 0; i < scene.others.size(); ++i) {
                    const CarriedCavity& other = scene.others[i];
                    const double reach = other.radiusMetres;
                    Assertions::require(other.radiusMetres >= 0.003 && other.radiusMetres <= 0.005 && std::abs(other.lateralMetres) + reach <= 0.019 + 1e-12 &&
                                            other.depthMetres - reach >= 0.001 - 1e-12 && other.depthMetres + reach <= 0.039 + 1e-12,
                                        "the {} cavity of scene {} is whole in the field of view, with 1 mm to spare", rankOf(i), number);
                    const double apart = std::hypot(other.lateralMetres - scene.cavityLateralMetres, other.depthMetres - scene.cavityDepthMetres);
                    Assertions::require(apart >= scene.cavityRadiusMetres * (1.0 + scene.cavityPulsation) + 2.0 * scene.wallThicknessMetres + other.radiusMetres + 0.001 - 1e-12,
                                        "the {} cavity of scene {} is clear of the first at its largest", rankOf(i), number);
                    for (std::size_t before = 0; before < i; ++before) {
                        const CarriedCavity& one = scene.others[before];
                        Assertions::require(std::hypot(other.lateralMetres - one.lateralMetres, other.depthMetres - one.depthMetres) >=
                                                one.radiusMetres + other.radiusMetres + 2.0 * scene.wallThicknessMetres + 0.001 - 1e-12,
                                            "the {} cavity of scene {} is clear of the {}", rankOf(i), number, rankOf(before));
                    }
                }
                Assertions::require(SimulatedUltrasoundSource::create(scene).has_value(), "and scene {} can be rendered", number);
            }
            std::println("of the scenes 1 to 200, {} have room for one cavity only, {} for two, {} for three and {} for four", given[1], given[2], given[3], given[4]);
            Assertions::assertTrue(given[1] <= 50, "most scenes have room for a second cavity");
            const std::string words = describeScene(withCavities(sceneOf(3), 2));
            Assertions::assertTrue(words.contains("a second cavity of") && words.contains("which does not pulsate and is carried by the tissue") && !describeScene(sceneOf(3)).contains("a second cavity"),
                                   words);
        })
        .Execute();
}};

const speclab::Register severalCavitiesAreCarried{"Several cavities are each carried by the tissue around the one that pulsates", "sources,unit", [] {
    return speclab::Test("SRC-SIM-011")
        .Then("of a scene of four, each of the three others is found where tissue that keeps its area puts it at each end of the cycle, with the area of its radius; two that would be in each other, and a fifth, are refused", [] {
            SimulatedUltrasoundConfig config;
            config.geometry = {256, 256};
            config.attenuation = 0.0;
            config.noiseDecibels = -200.0;
            config.framesPerSecond = 48.0;
            config.cyclesPerSecond = 1.0;
            config.cavityRadiusMetres = 0.005;
            config.cavityPulsation = 0.25;
            config.cavityLateralMetres = 0.0;
            config.cavityDepthMetres = 0.022;
            // One to the left, one to the right and higher, one to the right and lower.
            config.others = {{.radiusMetres = 0.0035, .lateralMetres = -0.0145, .depthMetres = 0.022},
                             {.radiusMetres = 0.003, .lateralMetres = 0.011, .depthMetres = 0.010},
                             {.radiusMetres = 0.004, .lateralMetres = 0.012, .depthMetres = 0.032}};
            struct Part {
                double left, right, top, bottom;
            };
            const std::array<Part, 3> parts{{{-0.0195, -0.0095, 0.016, 0.028}, {0.0065, 0.0165, 0.005, 0.0155}, {0.0065, 0.0185, 0.026, 0.0385}}};
            double farthest = 0.0;
            double leastMove = 1.0;
            for (std::size_t each = 0; each < config.others.size(); ++each) {
                const CarriedCavity& other = config.others[each];
                std::array<Dark, 2> found{};
                for (std::size_t end = 0; end < 2; ++end) {
                    SimulatedUltrasoundConfig of = config;
                    of.cyclePhase = end == 0 ? 0.25 : 0.75;
                    for (std::uint64_t seed = 1; seed <= 8; ++seed) {
                        of.seed = seed;
                        const Dark one = darkIn(of, 0, parts[each].left, parts[each].right, parts[each].top, parts[each].bottom);
                        found[end].area += one.area / 8.0;
                        found[end].across += one.across / 8.0;
                        found[end].depth += one.depth / 8.0;
                    }
                    // By hand, and not by the function of the source: r = sqrt(rho^2 - 5^2 + R^2), R = 6.25 or 3.75 mm.
                    const double rho = std::hypot(other.lateralMetres, other.depthMetres - 0.022);
                    const double radius = end == 0 ? 0.00625 : 0.00375;
                    const double scale = std::sqrt(rho * rho - 0.005 * 0.005 + radius * radius) / rho;
                    const double off = std::hypot(found[end].across - other.lateralMetres * scale, found[end].depth - 0.022 - (other.depthMetres - 0.022) * scale);
                    farthest = std::max(farthest, off);
                    Assertions::require(off < 0.0004, "the {} cavity is found {:.2f} mm from where the tissue carries it", rankOf(each), off * 1e3);
                    Assertions::assertNear(std::numbers::pi * other.radiusMetres * other.radiusMetres, found[end].area, 2.0 * std::numbers::pi * other.radiusMetres * 0.0006, "its area is that of its radius");
                }
                leastMove = std::min(leastMove, std::hypot(found[0].across - found[1].across, found[0].depth - found[1].depth));
            }
            std::println("three cavities carried by the first: found {:.2f} mm at most from where the tissue puts them; each moves by {:.2f} mm at least over the cycle", farthest * 1e3, leastMove * 1e3);
            Assertions::assertTrue(leastMove > 0.0005, "from one end of the cycle to the other each moves");

            SimulatedUltrasoundConfig touching = config;
            touching.others[2] = {.radiusMetres = 0.003, .lateralMetres = 0.011, .depthMetres = 0.019};
            const auto refused = SimulatedUltrasoundSource::create(touching);
            Assertions::require(!refused.has_value() && (refused.error().message.contains("the fourth cavity is") && refused.error().message.contains("they would be in each other")),
                                "two that would be in each other are refused: {}", refused ? "" : refused.error().message);
            SimulatedUltrasoundConfig five = config;
            five.others.push_back({.radiusMetres = 0.001, .lateralMetres = -0.015, .depthMetres = 0.005});
            Assertions::assertTrue(!SimulatedUltrasoundSource::create(five).has_value(), "and so is a fifth");
        })
        .Execute();
}};

const speclab::Register twoCavitiesPulsate{"Two cavities pulsate, each by its own cycle, in tissue that keeps its area", "sources,unit", [] {
    return speclab::Test("SRC-SIM-012")
        .Then("small pieces of tissue keep their area, each hole has the area of its radius at every instant whatever the other does, tissue is where it was when both cycles are where they were, and close to where the flow of two sources would take it; in the frames each is found where it is carried, with its area", [] {
            SimulatedUltrasoundConfig config;
            config.geometry = {256, 256};
            config.attenuation = 0.0;
            config.noiseDecibels = -200.0;
            config.framesPerSecond = 48.0;
            config.cavityRadiusMetres = 0.006;
            config.cavityPulsation = 0.25;
            config.cavityLateralMetres = -0.008;
            config.cavityDepthMetres = 0.020;
            config.cyclesPerSecond = 1.0;
            config.others = {{.radiusMetres = 0.005, .lateralMetres = 0.0095, .depthMetres = 0.020, .pulsation = 0.2, .cyclesPerSecond = 1.5, .cyclePhase = 0.3}};
            const CarriedCavity& second = config.others[0];
            double worstPiece = 0.0;
            double worstHole = 0.0;
            for (int instant = 0; instant < 24; ++instant) {
                const double seconds = static_cast<double>(instant) / 12.0; // over two seconds: two cycles of the first, three of the second
                const auto moved = [&](double across, double depth) { return carried(config, seconds, across, depth); };
                // The area a polygon encloses, by the sum of the triangles of its sides.
                const auto areaOf = [](const std::vector<std::pair<double, double>>& points) {
                    double twice = 0.0;
                    for (std::size_t i = 0; i < points.size(); ++i) {
                        const auto& [x, z] = points[i];
                        const auto& [nextX, nextZ] = points[(i + 1) % points.size()];
                        twice += x * nextZ - nextX * z;
                    }
                    return std::abs(twice) / 2.0;
                };
                // A small square of tissue, wherever it is out of the two holes.
                for (int column = 0; column < 12; ++column) {
                    for (int row = 0; row < 12; ++row) {
                        const double across = -0.019 + 0.0034 * column;
                        const double depth = 0.001 + 0.0034 * row;
                        if (std::hypot(across + 0.008, depth - 0.020) < 0.0063 || std::hypot(across - 0.0095, depth - 0.020) < 0.0053) {
                            continue;
                        }
                        constexpr double side = 2e-5;
                        const double area = areaOf({moved(across, depth), moved(across + side, depth), moved(across + side, depth + side), moved(across, depth + side)});
                        worstPiece = std::max(worstPiece, std::abs(area / (side * side) - 1.0));
                    }
                }
                // The edge of each hole: a circle at rest, and what the tissue makes of it.
                const auto holeOf = [&](double across, double depth, double radius) {
                    std::vector<std::pair<double, double>> edge;
                    for (int i = 0; i < 3600; ++i) {
                        const double angle = 2.0 * std::numbers::pi * i / 3600.0;
                        edge.push_back(moved(across + radius * (1.0 + 1e-9) * std::cos(angle), depth + radius * (1.0 + 1e-9) * std::sin(angle)));
                    }
                    return areaOf(edge);
                };
                // By hand, the radii at that instant.
                const double firstNow = 0.006 * (1.0 + 0.25 * std::sin(2.0 * std::numbers::pi * seconds));
                const double secondNow = 0.005 * (1.0 + 0.2 * std::sin(2.0 * std::numbers::pi * (1.5 * seconds + 0.3)));
                worstHole = std::max({worstHole, std::abs(holeOf(-0.008, 0.020, 0.006) / (std::numbers::pi * firstNow * firstNow) - 1.0),
                                      std::abs(holeOf(0.0095, 0.020, 0.005) / (std::numbers::pi * secondNow * secondNow) - 1.0)});
            }
            std::println("two cavities that pulsate: a square of tissue changes its area by {:.1e} of it at most, and a hole is that of its radius within {:.1e}", worstPiece, worstHole);
            Assertions::require(worstPiece < 1e-4, "tissue keeps its area: {}", worstPiece);
            Assertions::require(worstHole < 1e-5, "each hole has the area of its radius: {}", worstHole);
            // Both cycles are back where they were after two seconds: so is the tissue. Nothing drifts.
            const auto [early, earlyDepth] = carried(config, 0.2, 0.001, 0.012);
            const auto [late, lateDepth] = carried(config, 2.2, 0.001, 0.012);
            Assertions::assertTrue(std::hypot(early - late, earlyDepth - lateDepth) < 1e-12, "tissue comes back where it was");

            // The flow of two sources in a plane, each giving out the area its cavity gains, integrated from rest to an instant:
            // another way to move tissue that keeps its area, where neither cavity comes before the other.
            const auto flowed = [&](double across, double depth, double firstGrows, double secondGrows) {
                struct Point {
                    double x, z;
                };
                std::array<Point, 3> points{{{-0.008, 0.020}, {0.0095, 0.020}, {across, depth}}};
                const auto velocity = [&](const std::array<Point, 3>& at) {
                    std::array<Point, 3> v{};
                    for (std::size_t i = 0; i < 3; ++i) {
                        for (std::size_t source = 0; source < 2; ++source) {
                            if (i != source) {
                                const double x = at[i].x - at[source].x;
                                const double z = at[i].z - at[source].z;
                                const double grows = (source == 0 ? firstGrows : secondGrows) / 2.0 / (x * x + z * z); // d(r^2)/ds is what the square of the radius gains
                                v[i].x += grows * x;
                                v[i].z += grows * z;
                            }
                        }
                    }
                    return v;
                };
                constexpr int steps = 400;
                for (int step = 0; step < steps; ++step) {
                    const auto start = velocity(points);
                    std::array<Point, 3> middle = points;
                    for (std::size_t i = 0; i < 3; ++i) {
                        middle[i].x += start[i].x * 0.5 / steps;
                        middle[i].z += start[i].z * 0.5 / steps;
                    }
                    const auto half = velocity(middle);
                    for (std::size_t i = 0; i < 3; ++i) {
                        points[i].x += half[i].x / steps;
                        points[i].z += half[i].z / steps;
                    }
                }
                return std::pair{points[2].x, points[2].z};
            };
            SimulatedUltrasoundConfig both = config; // the two at their largest at the first instant
            both.cyclePhase = 0.25;
            both.others[0].cyclePhase = 0.25;
            double farthest = 0.0;
            double moves = 0.0;
            for (int column = 0; column < 14; ++column) {
                for (int row = 0; row < 14; ++row) {
                    const double across = -0.0195 + 0.003 * column;
                    const double depth = 0.0005 + 0.003 * row;
                    if (std::hypot(across + 0.008, depth - 0.020) < 0.0062 || std::hypot(across - 0.0095, depth - 0.020) < 0.0052) {
                        continue;
                    }
                    const auto [x, z] = carried(both, 0.0, across, depth);
                    const auto [flowX, flowZ] = flowed(across, depth, 0.0075 * 0.0075 - 0.006 * 0.006, 0.006 * 0.006 - 0.005 * 0.005);
                    farthest = std::max(farthest, std::hypot(x - flowX, z - flowZ));
                    moves = std::max(moves, std::hypot(x - across, z - depth));
                }
            }
            std::println("one law after the other, against the flow of two sources: {:.3f} mm apart at most, where tissue moves by up to {:.2f} mm", farthest * 1e3, moves * 1e3);
            Assertions::require(farthest < 0.00015, "the two ways put a point {} mm apart at most", farthest * 1e3);

            // In the frames: each cavity where the other puts it, at the four corners of the two cycles.
            const auto over = [&](SimulatedUltrasoundConfig of, double left, double right) {
                Dark mean;
                for (std::uint64_t seed = 1; seed <= 8; ++seed) {
                    of.seed = seed;
                    const Dark one = darkIn(of, 0, left, right, 0.008, 0.032);
                    mean.area += one.area / 8.0;
                    mean.across += one.across / 8.0;
                    mean.depth += one.depth / 8.0;
                }
                return mean;
            };
            for (const double firstEnd : {0.25, 0.75}) {
                for (const double secondEnd : {0.25, 0.75}) {
                    SimulatedUltrasoundConfig of = config;
                    of.cyclePhase = firstEnd;
                    of.others[0].cyclePhase = secondEnd;
                    const double firstNow = firstEnd == 0.25 ? 0.0075 : 0.0045;
                    const double secondNow = secondEnd == 0.25 ? 0.006 : 0.004;
                    // The second is carried by the first, 17.5 mm from it at rest; the first by the second, from there.
                    const double apart = std::sqrt(0.0175 * 0.0175 - 0.006 * 0.006 + firstNow * firstNow);
                    const double pushed = std::sqrt(apart * apart - 0.005 * 0.005 + secondNow * secondNow);
                    const double secondAt = -0.008 + apart;
                    const double firstAt = secondAt - pushed;
                    const double between = 0.5 * (firstAt + firstNow + secondAt - secondNow);
                    const Dark one = over(of, -0.0199, between);
                    const Dark other = over(of, between, 0.0199);
                    std::println("first at {:.1f} mm of radius, second at {:.1f}: found {:+.2f} and {:+.2f} mm across, for {:+.2f} and {:+.2f}; {:.0f} and {:.0f} mm2 for {:.0f} and {:.0f}", firstNow * 1e3, secondNow * 1e3,
                                 one.across * 1e3, other.across * 1e3, firstAt * 1e3, secondAt * 1e3, one.area * 1e6, other.area * 1e6, std::numbers::pi * firstNow * firstNow * 1e6,
                                 std::numbers::pi * secondNow * secondNow * 1e6);
                    Assertions::assertNear(firstAt, one.across, 0.0003, "the first is where the second pushes or draws it");
                    Assertions::assertNear(secondAt, other.across, 0.0003, "the second is where the first does");
                    Assertions::assertNear(0.020, one.depth, 0.0003, "the first stays at its depth");
                    Assertions::assertNear(0.020, other.depth, 0.0003, "and so does the second");
                    Assertions::assertNear(std::numbers::pi * firstNow * firstNow, one.area, 2.0 * std::numbers::pi * firstNow * 0.0006, "the first has the area of its radius");
                    Assertions::assertNear(std::numbers::pi * secondNow * secondNow, other.area, 2.0 * std::numbers::pi * secondNow * 0.0006, "and the second that of its own");
                }
            }

            double worstDrawn = 0.0;
            // Drawn from the number of the scene: its cavities stay where they were, and the second is whole at its largest.
            for (std::uint64_t number = 1; number <= 200; ++number) {
                const SimulatedUltrasoundConfig still = withCavities(sceneOf(number), 3);
                const SimulatedUltrasoundConfig scene = withSecondPulsating(still);
                Assertions::require(scene.others.size() == still.others.size(), "no cavity is added to scene {}", number);
                if (scene.others.empty()) {
                    continue;
                }
                const CarriedCavity& drawn = scene.others[0];
                Assertions::require(drawn.radiusMetres == still.others[0].radiusMetres && drawn.lateralMetres == still.others[0].lateralMetres && drawn.depthMetres == still.others[0].depthMetres &&
                                        drawn.pulsation >= 0.08 && drawn.pulsation <= 0.28 && drawn.radiusMetres * drawn.pulsation <= 0.001 + 1e-15 && drawn.cyclesPerSecond >= 0.8 &&
                                        drawn.cyclesPerSecond <= 1.8 && (scene.others.size() < 2 || scene.others[1].pulsation == 0.0) && withSecondPulsating(still).others == scene.others,
                                    "the second cavity of scene {} pulsates where it was, the same each time, and the third does not", number);
                // Every hole of it keeps the area it must have, over the cycles.
                for (int instant = 0; instant < 10; ++instant) {
                    const double seconds = 0.17 * instant;
                    const TissueMotion motion{scene, seconds};
                    const auto holeOf = [&](double across, double depth, double radius) {
                        double twice = 0.0;
                        auto [x, z] = motion.forward(across + radius, depth);
                        for (int i = 1; i <= 1440; ++i) {
                            const double angle = 2.0 * std::numbers::pi * i / 1440.0;
                            const auto [nextX, nextZ] = motion.forward(across + radius * std::cos(angle), depth + radius * std::sin(angle));
                            twice += x * nextZ - nextX * z;
                            x = nextX;
                            z = nextZ;
                        }
                        return std::abs(twice) / 2.0;
                    };
                    const double firstNow = cavityRadiusAt(scene, seconds);
                    worstDrawn = std::max(worstDrawn, std::abs(holeOf(scene.cavityLateralMetres, scene.cavityDepthMetres, scene.cavityRadiusMetres) / (std::numbers::pi * firstNow * firstNow) - 1.0));
                    for (const CarriedCavity& other : scene.others) {
                        const double now = cavityRadiusAt(other, seconds);
                        worstDrawn = std::max(worstDrawn, std::abs(holeOf(other.lateralMetres, other.depthMetres, other.radiusMetres) / (std::numbers::pi * now * now) - 1.0));
                    }
                }
                Assertions::require(SimulatedUltrasoundSource::create(scene).has_value(), "and scene {} can be rendered", number);
            }
            std::println("in the scenes 1 to 200, every hole is that of its radius within {:.1e}", worstDrawn);
            Assertions::require(worstDrawn < 1e-4, "every hole of every scene has the area it must have: {}", worstDrawn);
            const std::string words = describeScene(withSecondPulsating(withCavities(sceneOf(3), 2)));
            Assertions::assertTrue(words.contains("the tissue carries each of the two as the other changes") && !words.contains("does not pulsate"), words);
            SimulatedUltrasoundConfig wrong = config;
            wrong.others[0].pulsation = 1.0;
            Assertions::assertTrue(!SimulatedUltrasoundSource::create(wrong).has_value() && second.pulsation == 0.2, "a cavity that would close is refused");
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

const speclab::Register leavesThePlane{"A probe out of the plane of the cavity cuts less of it, then none, in other tissue", "sources,unit", [] {
    return speclab::Test("SRC-SIM-014")
        .Then("the disc that is seen has the area a plane cuts in a sphere; past its radius there is uniform tissue as bright as any; the tissue of a probe one slice away is other tissue, that of one half as far has half of its intensity in common; and what cannot be seen from is refused", [] {
            // The area that is dark: the cavity returns 30 dB less than the tissue, and each pixel says which it is by its mean over eight seeds.
            const auto radiusSeen = [](double away) {
                SimulatedUltrasoundConfig config;
                config.geometry = {256, 256};
                config.cavityPulsation = 0.0;
                config.wallThicknessMetres = 0.0;
                config.attenuation = 0.0;
                config.noiseDecibels = -200.0;
                std::vector<double> mean(256 * 256);
                for (std::uint64_t seed = 1; seed <= 8; ++seed) {
                    config.seed = seed;
                    const auto envelope = envelopeOf(config, 0, {.outOfPlaneMetres = away});
                    for (std::size_t i = 0; i < mean.size(); ++i) {
                        mean[i] += static_cast<double>(envelope[i]) / 8.0;
                    }
                }
                const double half = std::sqrt(std::numbers::pi / 2.0) / 2.0;
                const double pixel = config.widthMetres / 256.0 * config.depthMetres / 256.0;
                return std::sqrt(static_cast<double>(std::ranges::count_if(mean, [&](double value) { return value < half; })) * pixel / std::numbers::pi);
            };
            const double whole = radiusSeen(0.0);
            const double cut = radiusSeen(0.005);
            const double other = radiusSeen(-0.005);
            const double small = radiusSeen(0.007);
            const double none = radiusSeen(0.0085);
            std::println("a sphere of 8 mm seen with a radius of {:.2f} mm, {:.2f} mm from 5 mm away, {:.2f} mm from 7 mm, {:.2f} mm from 8.5 mm", whole * 1e3, cut * 1e3, small * 1e3, none * 1e3);
            Assertions::assertNear(0.008, whole, 0.0004, "in the plane of its centre, its radius");
            Assertions::assertNear(std::sqrt(0.008 * 0.008 - 0.005 * 0.005), cut, 0.0004, "5 mm away, that of the disc the plane cuts");
            Assertions::assertNear(cut, other, 0.0004, "as much on the other side");
            Assertions::assertNear(std::sqrt(0.008 * 0.008 - 0.007 * 0.007), small, 0.0004, "and 7 mm away");
            Assertions::assertTrue(none < 0.0010, "past its radius nothing is seen of it");

            // Tissue: as bright from everywhere, and other tissue from a slice away.
            const SimulatedUltrasoundConfig tissue = uniformTissue();
            const auto here = envelopeOf(tissue);
            const auto alike = [&](double away) {
                const auto there = envelopeOf(tissue, 0, {.outOfPlaneMetres = away});
                Assertions::assertNear(std::sqrt(std::numbers::pi / 2.0), meanOver(there, 256, 0, 0, 256, 256), 0.04, "tissue is as bright from there");
                std::array<double, 5> sums{};
                for (std::size_t i = 0; i < here.size(); ++i) {
                    const double a = static_cast<double>(here[i]) * static_cast<double>(here[i]);
                    const double b = static_cast<double>(there[i]) * static_cast<double>(there[i]);
                    sums[0] += a;
                    sums[1] += b;
                    sums[2] += a * a;
                    sums[3] += b * b;
                    sums[4] += a * b;
                }
                const double n = static_cast<double>(here.size());
                return (sums[4] / n - sums[0] / n * sums[1] / n) / std::sqrt((sums[2] / n - sums[0] / n * sums[0] / n) * (sums[3] / n - sums[1] / n * sums[1] / n));
            };
            const double halfway = alike(tissue.sliceMetres / 2.0);
            const double apart = alike(tissue.sliceMetres);
            const double farther = alike(2.5 * tissue.sliceMetres);
            std::println("intensity in common with the plane of the cavity: {:.3f} from half a slice away, {:.3f} from one, {:.3f} from two and a half", halfway, apart, farther);
            // The echo keeps cos(45 degrees) of its amplitude at half a slice, and the intensity of speckle correlates as the square of it.
            Assertions::assertNear(0.5, halfway, 0.08, "half of the intensity is in common");
            Assertions::assertNear(0.0, apart, 0.08, "nothing is, from a slice away");
            Assertions::assertNear(0.0, farther, 0.08, "nor from further");

            SimulatedUltrasoundConfig two;
            two.others.push_back({.radiusMetres = 0.003, .lateralMetres = 0.0155, .depthMetres = 0.034});
            Assertions::assertTrue(SimulatedUltrasoundSource::render(two, 0).has_value() && !SimulatedUltrasoundSource::render(two, 0, {.outOfPlaneMetres = 0.001}).has_value(), "with two cavities a probe stays in their plane");
            Assertions::assertTrue(!SimulatedUltrasoundSource::render({}, 0, {.outOfPlaneMetres = 0.2}).has_value() &&
                                       !SimulatedUltrasoundSource::render({}, 0, {.outOfPlaneMetres = std::numeric_limits<double>::quiet_NaN()}).has_value() &&
                                       !SimulatedUltrasoundSource::render({.sliceMetres = 0.0}, 0).has_value() &&
                                       !SimulatedUltrasoundSource::render({.sliceMetres = 1e-300}, 0, {.outOfPlaneMetres = 0.1}).has_value() &&
                                       SimulatedUltrasoundSource::render({.sliceMetres = SimulatedUltrasoundSource::thinnestSlice}, 0, {.outOfPlaneMetres = -0.1}).has_value(),
                                   "a place too far, one that is not a number, a slice of nothing and one too thin to be numbered are refused");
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
