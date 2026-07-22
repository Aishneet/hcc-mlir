add_mlir_library(HCCConversions
  ConvertLinalgToCim.cpp
  ConvertCimToCimisa.cpp

  DEPENDS
    MLIRCimIncGen
    MLIRCimisaIncGen

  LINK_LIBS PUBLIC
    CIM
    CIMISA
    MLIRArithDialect
    MLIRBufferizationDialect
    MLIRFuncDialect
    MLIRLinalgDialect
    MLIRMemRefDialect
    MLIRSCFDialect
    MLIRTensorDialect
    MLIRTransformUtils
)