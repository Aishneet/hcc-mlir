#pragma once

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "cim/CimOps.h"
// #include "mlir/Dialect/Func/IR/FuncOps.h"
#include <memory>


namespace cim {
// namespace func = mlir::func;
#define GEN_PASS_DECL
#include "cim/CimPasses.h.inc"

std::unique_ptr<mlir::Pass> createConvertLinalgToCimPass(ConvertLinalgToCimOptions options={});
// std::unique_ptr<mlir::Pass> createDCEPass();

#define GEN_PASS_REGISTRATION
#include "cim/CimPasses.h.inc"

}