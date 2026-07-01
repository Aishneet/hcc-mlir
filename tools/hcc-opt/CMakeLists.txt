add_mlir_tool(hcc-opt
  main.cpp
)

target_link_libraries(hcc-opt
  PRIVATE
  HCCPasses
  MLIRIR
  MLIRPass
  MLIRSupport
  MLIRParser
  MLIROptLib
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRTensorDialect
  MLIRArithDialect
  MLIRMathDialect
)