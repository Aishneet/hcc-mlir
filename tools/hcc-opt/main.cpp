#include "hcc/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;

  // Register only the dialects your IR and pass use.
  registry.insert<mlir::func::FuncDialect,
                  mlir::linalg::LinalgDialect,
                  mlir::tensor::TensorDialect,
                  mlir::arith::ArithDialect,
                  mlir::math::MathDialect,
                  mlir::cf::ControlFlowDialect>();

  // Register your custom passes.
  hcc::registerHCCPasses();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "HCC MLIR optimizer\n", registry));
}