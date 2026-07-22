#include "hcc/Passes.h"
#include "cim/CimDialect.h"
#include "cim/CimPasses.h"
#include "cimisa/CimisaDialect.h"
#include "cimisa/CimisaPasses.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

#include "llvm/Support/InitLLVM.h"

int main(int argc, char **argv) {
  llvm::InitLLVM y(argc, argv);

  mlir::DialectRegistry registry;
  registry.insert<cim::CimDialect, cimisa::CimisaDialect>();

  mlir::registerAllDialects(registry);
  mlir::registerAllExtensions(registry);
  mlir::registerAllPasses();

  hcc::registerHCCPasses();
  cim::registerPasses();
  cimisa::registerPasses();

  return mlir::failed(mlir::MlirOptMain(argc, argv, "hcc-opt\n", registry))
             ? 1
             : 0;
}