# ADR-003: cppmcache as the compiler cache

## Status
Accepted (2026-12-23)

## Context
A project made of named modules gains little from the usual compiler caches: ccache's manual
states that it does not support standard C++ modules and passes most such compilations to the
compiler. [cppmcache](https://github.com/ambroise-leclerc/cppmcache) is a compiler launcher
designed for modules: it restores an interface unit with both its object and its BMI, and the
units that import it.

It was used as the launcher for every build made while this project was set up (version 0.8.0,
built from source). No timing was recorded for WorldBolt itself: the project is small, and its
dependencies (SpecLab, WebFront) dominate a clean build. The figures in cppmcache's own
documentation are for other projects and are not repeated here.

## Medical Device Considerations
- **IEC 62304 §5.1.4 (tools).** A compiler cache can, if wrong, give a binary that does not match
  its sources. That is a tool risk: it is listed in the risk management file (hazard H-07).
- **Mitigation.** The cache is optional and never needed for a correct build; CI can be run without
  it; a release build is made with `WORLDBOLT_COMPILER_CACHE=OFF` (rule recorded in the software
  development plan).
- It is a build tool, not SOUP: it is not part of the delivered software. It is listed with the
  tools in `software_development_file/regulatory/IEC_62304/SOUP.md`.

## Decision
1. `cmake/CompilerCache.cmake` sets cppmcache as `CMAKE_CXX_COMPILER_LAUNCHER` when it finds it
   (`WORLDBOLT_COMPILER_CACHE=AUTO`, the default), requires it with `ON`, and ignores it with `OFF`.
2. The minimum version is **0.8.0**, the one the project was set up with. An older one stops the
   configuration.
3. A launcher given by the caller on the command line is left as it is.
4. **A release build does not use a compiler cache.**

## Alternatives Considered
- **ccache or sccache.** They do not cache module units, which are most of this project.
- **No cache.** Correct, and slower during development and in CI.
- **Building cppmcache inside this build with CPM.** Possible (it documents `cppmcache_enable`),
  but it adds its build to every clean configuration. A binary on `PATH` or the GitHub Action is
  enough.

## Consequences
### Positive
- Rebuilds after a change that leaves an interface's BMI unchanged are restored from the cache.
- Nothing changes for someone who does not have it: the build runs without a cache.

### Negative
- cppmcache is a prototype by its own description. A wrong hit is possible; the rule for releases
  exists for that reason.

### Risks
- A cache shared between machines widens the trust boundary to whoever can write to it. No remote
  cache is configured; adding one needs a security review (IEC 81001-5-1 file).

## Verification
The configuration prints which launcher it uses. CI prints the cache statistics after the build.
