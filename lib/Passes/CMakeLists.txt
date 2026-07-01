add_mlir_library(HCCPasses
  mark_attention_core.cpp

  LINK_LIBS PUBLIC
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRTensorDialect
  MLIRArithDialect
  MLIRMathDialect
  MLIRPass
  MLIRIR
)