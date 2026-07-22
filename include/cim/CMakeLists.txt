# include/cim/CMakeLists.txt
add_mlir_dialect(Cim cim)

# Ops
set(LLVM_TARGET_DEFINITIONS CimOps.td)
mlir_tablegen(CimOps.h.inc -gen-op-decls)
mlir_tablegen(CimOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(MLIRCimOpsIncGen)

# Pass declarations
set(LLVM_TARGET_DEFINITIONS CimPasses.td)
mlir_tablegen(CimPasses.h.inc -gen-pass-decls)
add_public_tablegen_target(MLIRCimPassesIncGen)