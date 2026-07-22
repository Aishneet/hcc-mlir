#ifndef CIMISA_DIALECT_TD
#define CIMISA_DIALECT_TD

include "mlir/IR/OpBase.td"

// Dialect declaration

def CimisaDialect : Dialect {
  let summary = "ISA dialect for Cim";
  let description = [{
    A ISA dialect for Cim (Processing-In-Memory) hardware.
  }];
  let name = "cimisa"; // namespace
  let cppNamespace = "::cimisa"; // C++ namespace
  // Dialect dependencies (strings are the dialect names)
  /*let dependentDialects = [
    "arith::ArithDialect",
    "func::FuncDialect",
    "tensor::TensorDialect",
    "memref::MemRefDialect",
    "linalg::LinalgDialect",
    "affine::AffineDialect"
  ];*/
  // extra in c++:
  let extraClassDeclaration = [{
    // Add any custom methods or members here
    void printDebugInfo() const;
    int customCounter = 0;
  }];

}



#endif
