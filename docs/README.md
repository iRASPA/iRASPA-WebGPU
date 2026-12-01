# Documentation (Doxygen)

Builds HTML documentation with [Doxygen](https://www.doxygen.nl/) and
[doxygen-awesome-css](https://github.com/jothepro/doxygen-awesome-css).

## Prerequisites

```bash
# macOS
brew install doxygen

# or: apt install doxygen
```

Graphviz (`dot`) is optional; `HAVE_DOT` is disabled in `Doxyfile`.

## Build (script)

From the repository root:

```bash
./scripts/build-docs.sh
# → build/html/index.html
```

## Build (CMake custom target)

```bash
cmake -S docs -B docs/_cmake_build
cmake --build docs/_cmake_build --target documentation
```

CSS theme files are refreshed from upstream when using the CMake target.

Open `build/html/index.html` in a browser.
