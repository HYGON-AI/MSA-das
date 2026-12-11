#include <pybind11/pybind11.h>

// Stage translation units register their operators with PyTorch at load time.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.doc() = "MSA2 operators for gfx946"; }
