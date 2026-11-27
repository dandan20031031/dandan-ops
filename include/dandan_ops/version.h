#pragma once

// Single contract version for the compiled extension.
//
// Every operator schema lives in a per-family TORCH_LIBRARY_FRAGMENT, but the
// version itself has exactly one definition: bindings.cpp exposes it as
// dandan_ops_contract_version() and w4a16_contract_version(), and the Python
// loader (plus the engine at startup) refuses a binary that answers with a
// different value. Bump it whenever an interface is added or changed; the old
// per-family version functions are gone so a stale .pyd cannot half-match the
// Python layer.
namespace dandan_ops {

constexpr long long kContractVersion = 4;

}  // namespace dandan_ops
