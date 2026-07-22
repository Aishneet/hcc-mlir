#include/cimisa/CMakeLists.txt
add_mlir_dialect(Cimisa cimisa)

set(LLVM_TARGET_DEFINITIONS CimisaOps.td)
mlir_tablegen(CimisaOps.h.inc -gen-op-decls)
mlir_tablegen(CimisaOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(MLIRCimisaOpsIncGen)

set(LLVM_TARGET_DEFINITIONS CimisaPasses.td)
mlir_tablegen(CimisaPasses.h.inc -gen-pass-decls)
add_public_tablegen_target(MLIRCimisaPassesIncGen)