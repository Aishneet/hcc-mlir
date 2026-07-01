#pragma once

#include "mlir/Pass/Pass.h"
#include <memory>

namespace hcc {

std::unique_ptr<mlir::Pass> createMarkAttentionCoreGpuPass();
std::unique_ptr<mlir::Pass> createVerifyAttentionCoreGpuPass();

void registerHCCPasses();

} // namespace hcc