// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.sources.camera
// Role: the camera of a build for a system whose cameras the workshop cannot read: it says so.

module worldbolt.sources.camera;

import std;
import worldbolt.core;

namespace worldbolt {

Result<std::shared_ptr<CameraDevice>> openCamera(const std::filesystem::path&) {
    return fail(ErrorCode::Unsupported, "cameras are read on Linux only: this build has no way to read one");
}

} // namespace worldbolt
