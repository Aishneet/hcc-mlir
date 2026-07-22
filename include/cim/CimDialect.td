#ifndef CIM_DIALECT_TD
#define CIM_DIALECT_TD

include "mlir/IR/OpBase.td"

// Dialect declaration

def CimDialect : Dialect {
  let summary = "middle-level dialect for Cim";
  let description = [{
    A middle-level dialect placed after Linalg for offloading matrix operations to Cim (Processing-In-Memory) hardware.
  }];
  let name = "cim"; // namespace
  let cppNamespace = "::cim"; // C++ namespace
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
