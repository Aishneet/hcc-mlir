#pragma once

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "cimisa/CimisaOps.h"
// #include "mlir/Dialect/Func/IR/FuncOps.h"
#include <memory>


namespace cimisa {
// namespace func = mlir::func;
#define GEN_PASS_DECL
#include "cimisa/CimisaPasses.h.inc"

std::unique_ptr<mlir::Pass> createConvertCimToCimisaPass(ConvertCimToCimisaOptions options={});

std::unique_ptr<mlir::Pass>
createSplitCimisaHostDevicePass(
    SplitCimisaHostDeviceOptions options = {});

std::unique_ptr<mlir::Pass>
createConvertCimisaToRuntimeCallPass();

std::unique_ptr<mlir::Pass>
createEmitCimisaBinaryPass(
    EmitCimisaBinaryOptions options = {});

std::unique_ptr<mlir::Pass> createConvertLinalgToRuntimeCallPass();
// std::unique_ptr<mlir::Pass> createDCEPass();
// should add one binary generation one
#define GEN_PASS_REGISTRATION
#include "cimisa/CimisaPasses.h.inc"

}