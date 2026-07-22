#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Interfaces/FunctionImplementation.h"
#include "mlir/InitAllDialects.h"


#include "cimisa/CimisaDialect.h"
#include "cimisa/CimisaOps.h"

#include "cimisa/CimisaDialect.cpp.inc"
#define GET_OP_CLASSES
#include "cimisa/Cimisa.cpp.inc"

using namespace mlir;
using namespace cimisa;


void CimisaDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "cimisa/Cimisa.cpp.inc"
  >();
 // registerTypes();
}

// parse and print for GemvOp
mlir::ParseResult GemvOp::parse(::mlir::OpAsmParser &parser, ::mlir::OperationState &result) {
  mlir::OpAsmParser::UnresolvedOperand aRawOperands[1]; // this 1 is the size
  mlir::OpAsmParser::UnresolvedOperand bRawOperands[1];
  ArrayRef<mlir::OpAsmParser::UnresolvedOperand> aOperands(aRawOperands); // constructor that construct aOperands which point to aRawOperands
  ArrayRef<mlir::OpAsmParser::UnresolvedOperand> bOperands(bRawOperands);
  
  Type aTypes[1];
  Type bTypes[1];
  Type outputTypes[1];

  // read the input + check
  // in c++, success means false(no error) and failure means true(has error)
  // 1.  $A
  if (parser.parseOperand(aRawOperands[0]))
    return failure();
  
  // 2.  `,`
  if (parser.parseComma())
    return failure();

  // 3.  $B
  if (parser.parseOperand(bRawOperands[0]))
    return failure();

  // 4.  attr-dict
  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();

  // 5.  `:`
  if (parser.parseColon())
    return failure();

  // 6.  `(`
  if (parser.parseLParen())
    return failure();

  // 7.  type($A)  type($B)
  if (parser.parseType(aTypes[0]) || parser.parseComma() || parser.parseType(bTypes[0]))
    return failure();

  // 8.  `)`
  if (parser.parseRParen())
    return failure();

  // 9.  `->`
  if (parser.parseArrow())
    return failure();

  // 10.  type($output)
  if (parser.parseType(outputTypes[0]))
    return failure();

  //  matching the value with the type
  if (parser.resolveOperands(aOperands, aTypes, parser.getCurrentLocation(), result.operands))
    return failure();
  if (parser.resolveOperands(bOperands, bTypes, parser.getCurrentLocation(), result.operands))
    return failure();

  // add types
  result.addTypes(outputTypes);
  return success();
}

void GemvOp::print(mlir::OpAsmPrinter &p) {
  //  format: $A `,` $B attr-dict `:` `(` type($A) `,` type($B) `)` `->` type($output)
  p << " " << getA() << ", " << getB();
  
  p.printOptionalAttrDict(getOperation()->getAttrs(), /*elidedAttrs=*/{});
  
  p << " : (" << getA().getType() << ", " << getB().getType() << ") -> " 
    << getOutput().getType();
}

// Verifier for making sure Matmul is GEMV
LogicalResult GemvOp::verify() {
  // 1) checn input and output operand (A, x) result (y)
  /*
  if (getNumOperands() != 2)
    return emitOpError("expects exactly 2 operands: (A, x)");
  if (getNumResults() != 1)
    return emitOpError("expects exactly 1 result (y)");
  */
  if ((*this)->getNumOperands() != 2)
    return emitOpError("expects exactly 2 operands: (A, B)");
  if ((*this)->getNumResults() != 1)
    return emitOpError("expects exactly 1 result (y)");
  // 2) check ShapedType--show be tensor/memref
  Value A = getOperand(0);
  Value B = getOperand(1);
  Value y = getResult();

  auto AType = mlir::dyn_cast<ShapedType>(A.getType());
  auto BType = mlir::dyn_cast<ShapedType>(B.getType());
  auto yType = mlir::dyn_cast<ShapedType>(y.getType());
  if (!AType || !BType || !yType)
    return emitOpError("operands/results must be shaped types (tensor/memref)");

  // 3) rank check 
  /* follow the pytorch style
  // A rank==2, x rank==1, y rank==1
  if (AType.getRank() != 2)
    return emitOpError("operand 'A' must be rank-2 (matrix), got rank ")
           << AType.getRank();
  if (xType.getRank() != 1)
    return emitOpError("operand 'x' must be rank-1 (vector), got rank ")
           << xType.getRank();
  if (yType.getRank() != 1)
    return emitOpError("result 'y' must be rank-1 (vector), got rank ")
           << yType.getRank();
  */
  if (AType.getRank() != 2 || BType.getRank() != 2 || yType.getRank() != 2) {
    return emitOpError("For Cimisa GEMV, all operands must be rank-2 matrices (e.g., 1xK * KxN)");
  }

  // 4) get deminsion
  int64_t m = AType.getDimSize(0); // A column
  int64_t k_a = AType.getDimSize(1); // A row
  int64_t k_b = BType.getDimSize(0); // B column
  int64_t n = BType.getDimSize(1); // B row
  
  // 5) check if it is GEMV
  // case 1:  (1 x K) * (K x N) -> (1 x N)
  // case 2:  (M x K) * (K x 1) -> (M x 1)
  // no more other case because the k == k
  bool isRowVector = (m == 1);
  bool isColVector = (n == 1);

  if (!isRowVector && !isColVector) {
    return emitOpError("This operation is a GEMM (Matrix-Matrix). Cimisa GEMV requires either LHS row count or RHS column count to be 1.");
  }

  // 6)  (Contracting dimension)
  if (!ShapedType::isDynamic(k_a) && !ShapedType::isDynamic(k_b) && k_a != k_b) {
    return emitOpError("K-dimension mismatch: A.cols (") << k_a << ") must match B.rows (" << k_b << ")";
  }

  // 7) check y shape
  if (!ShapedType::isDynamic(yType.getDimSize(0)) && yType.getDimSize(0) != m)
    return emitOpError("Result row count must match A row count");
  if (!ShapedType::isDynamic(yType.getDimSize(1)) && yType.getDimSize(1) != n)
    return emitOpError("Result column count must match B column count");

  return success();


}
