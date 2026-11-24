#pragma once

// Single contract version for the compiled extension.
//
// Every operator schema lives in a per-family TORCH_LIBRARY_FRAGMENT, but the
// version itself has exactly one definition: bindings.cpp exposes it as
// dandan_ops_contract_version(), and the Python loader refuses a binary that
// does not answer with this value. Bump it only when an existing schema
// changes incompatibly; the old per-family version functions are gone so a
// stale .pyd cannot half-match the Python layer.
namespace dandan_ops {

constexpr long long kContractVersion = 1;

}  // namespace dandan_ops
