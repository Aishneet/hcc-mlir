#lib/Dialects/CIM/CMakeLists.txt
add_mlir_dialect_library(CIM
  cim.cpp
  DEPENDS
    MLIRCimIncGen
    MLIRCimOpsIncGen
  LINK_LIBS PUBLIC
    MLIRIR
)