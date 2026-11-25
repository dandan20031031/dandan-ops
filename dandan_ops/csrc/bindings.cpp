#include <pybind11/pybind11.h>
#include <torch/library.h>

#include <dandan_ops/version.h>

// Operator schemas and implementations are registered by each device launcher
// through TORCH_LIBRARY_FRAGMENT(dandan_ops, ...). This translation unit owns
// the module handle and the one contract version the Python loader and the
// inference engine validate at startup.
TORCH_LIBRARY_FRAGMENT(dandan_ops, m) {
    m.def("dandan_ops_contract_version() -> int",
          []() -> int64_t { return dandan_ops::kContractVersion; });
    // Historical name the engine checks; kept as an alias so one binary serves
    // both the library loader and the engine's startup validation.
    m.def("w4a16_contract_version() -> int",
          []() -> int64_t { return dandan_ops::kContractVersion; });
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
