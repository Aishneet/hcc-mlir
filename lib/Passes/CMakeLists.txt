add_mlir_library(HCCPasses
  mark_attention_core.cpp
  EmitCimisaBinary.cpp
  SplitCimisaHostDevice.cpp
  ConvertCimisaToRuntimeCallPass.cpp
  ConvertLinalgToRuntimeCallPass.cpp

  DEPENDS
    MLIRCimPassesIncGen
    MLIRCimisaPassesIncGen

  LINK_LIBS PUBLIC
    CIM
    CIMISA
    HCCConversions
    MLIRIR
    MLIRPass
    MLIRTransformUtils
)