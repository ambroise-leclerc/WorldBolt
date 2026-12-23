# ADR-002: C++23 named modules with `import std`, GCC 16, CMake 4.0 to 4.3

## Status
Accepted (2026-12-23)

## Context
The workshop is written in C++23 with named modules. Modules give each part of the workshop an
explicit interface and make the dependency between parts a statement in the source (`import`)
that the build checks. They are also recent: `import std` is still an experimental feature of
CMake, gated by an identifier that changes from one CMake series to the next, and compilers differ
in what they accept.

What was observed when the project was set up, on Linux x86-64:
- GCC 16.1.0 with CMake 4.2.3 and Ninja builds the six modules of the library, the application and
  the specifications with `-Wall -Wextra -Wpedantic -Wconversion -Werror` and others
  (`cmake/CompilerWarnings.cmake`).
- GCC 15 cannot build SpecLab, the test framework (ADR-008): its `std` module fails to load. MduX
  and SpecLab record the same finding and set the same floor.
- GCC 16.1.0 fails with an internal compiler error on stdexec, a dependency of WebFront, as soon as
  module support is enabled for the translation unit that includes it. ADR-004 deals with that.
- CMake 4.4 and later have not been tried here. MduX records that 4.4 breaks `import std` for
  targets whose flags differ from those of the `std` target.

## Medical Device Considerations
- **IEC 62304 §5.1.4 and §8 (tools and configuration).** The compiler and the build system are
  part of the configuration. A build with an untried toolchain is a result nobody has looked at,
  so the configuration refuses it instead of warning.
- **Segregation (IEC 62304 §5.3.5).** Named modules make the layering of ADR-005 checkable: a
  module that imports one it should not is visible in one line of its interface.
- No direct effect on usability or security.

## Decision
1. The language is **C++23**, with extensions off. Code is organised in **named modules**; a module
   interface is a `.cppm` file. The standard library is used through **`import std;`**.
2. The supported toolchain is **GCC 16 or later** on Linux, with **Ninja** and **CMake 4.0 to
   4.3**. `CMakeLists.txt` stops with an error on another compiler, an older GCC, another
   generator or CMake 4.4 and later.
3. A header (`#include`) is used only where a module cannot be: at the boundary with a library
   that is compiled without modules (ADR-004), and for test helpers that need `import std;` from
   the including file.
4. Warnings are errors for WorldBolt's own targets (`WORLDBOLT_WARNINGS_AS_ERRORS`, on by
   default), and they are not applied to dependencies.
5. Another compiler or platform is added by a new ADR that records the build that passed.

## Alternatives Considered
- **Headers, no modules.** Works everywhere, but gives up the checked interfaces, and it is not
  what the project sets out to exercise.
- **Clang with libc++ from the start.** MduX and SpecLab build with it. It is not installed on the
  development machine, so it could not be verified here; claiming it would be a guess.
- **Accepting any CMake 4.x.** The `import std` gate differs per series; an unknown series would
  fail later with a less readable error.

## Consequences
### Positive
- One toolchain, verified, and a configuration that says so.
- Interfaces between parts are explicit and small.

### Negative
- Contributors need GCC 16, which few distributions package yet. CI uses the `gcc:16.1.0`
  container image.
- No Windows or macOS build for now.

### Risks
- A GCC 16 point release may break module builds (SpecLab records that 16.2.0 does for its tree).
  CI pins the image by version; a compiler change is a reviewed change.

## Verification
The checks are in `CMakeLists.txt` and run at every configuration. CI builds and tests with GCC
16.1.0 on every push and pull request (`.github/workflows/ci.yml`).
