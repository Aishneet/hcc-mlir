#ifndef CIMISA_OPS_TD
#define CIMISA_OPS_TD

include "mlir/IR/OpBase.td"
include "CimisaDialect.td"
//include "CimisaTypes.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/OpAsmInterface.td"
//include "mlir/Dialect/Linalg/IR/LinalgBase.td"
include "mlir/Interfaces/IndexingMapOpInterface.td"
include "mlir/Dialect/Utils/StructuredOpsUtils.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/IR/RegionKindInterface.td"

// mnemonic 指名字
// wrapper 
class CimisaOp<string mnemonic, list<Trait> traits = []> :
    Op<CimisaDialect, mnemonic, traits>;

// cimisa gemv(sepicial type of matmul): consume tokens, produce a token (device handle/result)
def GemvOp : CimisaOp<"gemv", []> {
  let summary = "Cimisa side gemv(matmul) consuming tokens and producing a result token.";
  let description = [{
    This op represents the execution of matmul GEMV on the Cimisa device.
    It consumes tokens returned by cimisa.send and returns a token referring to device result.
  }];

  let arguments = (ins
      AnyShaped:$A,   // matrix rank =2
      AnyShaped:$B // also a matrix to follow the pytorch style instead of vector rank = 1
      //BoolAttr:$transposeA  // do not need if we are having m * m // constant / metadata
    );
    let results = (outs AnyShaped:$output);
    let hasVerifier = 1; // make sure matmul GEMV
    let hasCustomAssemblyFormat = 1;// for easliy write test file
    // let assemblyFormat = "$A `,` $B attr-dict `:` `(` type($A) `,` type($B) `)` `->` type($output)"; 
    // need to update based on the real hardware


}


#endif //Cimisa_OPS_TD
