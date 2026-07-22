add_mlir_dialect_library(CIMISA
  cimisa.cpp
  DEPENDS
    MLIRCimisaIncGen
    MLIRCimisaOpsIncGen
  LINK_LIBS PUBLIC
    MLIRIR
)