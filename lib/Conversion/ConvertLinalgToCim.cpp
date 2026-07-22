#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"
#include "cim/CimDialect.h"
#include "cim/CimOps.h"
//#include "CimTypes.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
// #include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
// #include "mlir/Conversion/LLVMCommon/TypeConverter.h"
// #include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#define GEN_PASS_DEF_CONVERTLINALGTOCIM
#include "cim/CimPasses.h"

#include "mlir/Transforms/DialectConversion.h"


using namespace mlir;
using namespace llvm;
using namespace cim;

// constraint that only gemv will be pass in
// checking that at least 1 demension is 1
static LogicalResult checkGemvConstraints(Value A, Value B) {
  // llvm::errs() << "DEBUG: Constraint function is being called!\n";
  auto AType = mlir::dyn_cast<ShapedType>(A.getType());
  auto BType = mlir::dyn_cast<ShapedType>(B.getType());
  // auto yType = mlir::dyn_cast<ShapedType>(result.getType());
  // check shapetype -- should be tensor/memref
  if (!AType || !BType ) return failure();// operands/results must be shaped types (tensor/memref)");


  // rank check
  if (AType.getRank() != 2 || BType.getRank() != 2 ) return failure(); // ("For Cim GEMV, all operands must be rank-2 matrices");

  // check deminsion
  int64_t m = AType.getDimSize(0); // A column
  int64_t k_a = AType.getDimSize(1); // A row
  int64_t k_b = BType.getDimSize(0); // B column
  int64_t n = BType.getDimSize(1); // B row

  // llvm::errs() << "Checking dimensions: M=" << m << ", N=" << n << "\n";

  // check if it is GEMV
  bool isRowVector = (m == 1);
  bool isColVector = (n == 1);

  if (!isRowVector && !isColVector) return failure(); // ()"Not a GEMV. Requires either LHS row count or RHS column count to be 1.");

  if (!ShapedType::isDynamic(k_a) && !ShapedType::isDynamic(k_b) && k_a != k_b) return failure(); // ("K-dimension mismatch");

  return success();
}


// Pattern to get the linalg.Matmul to cim.gemv
struct MatmulOpPat: public OpRewritePattern<linalg::MatmulOp> {
  using OpRewritePattern<linalg::MatmulOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::MatmulOp op, PatternRewriter & rewriter) const override{
    Location loc = op.getLoc();

    //  linalg.matmul: inputs = {A, B}, outputs = {C}
    if (op.getInputs().size() < 2) return failure();
    Value A = op.getInputs()[0];
    Value B = op.getInputs()[1];
    Value C = op.getOutputs()[0]; //  inplace C 


    // constraint that only gemv will be pass in
    // checking that at least 1 demension is 1
    
    if(failed(checkGemvConstraints(A,B))) return failure(); 

    // remove the send and receive
    // get cim.gemv
    auto gemv = rewriter.create<cim::GemvOp>(loc, C.getType(), ValueRange{A, B});

    // replace matmul with gemv
    rewriter.replaceOp(op, gemv.getResult());

    return success();


  }
};
   
struct ConvertLinalgToCimPass : cim::impl::ConvertLinalgToCimBase<ConvertLinalgToCimPass> {
  using cim::impl::ConvertLinalgToCimBase<ConvertLinalgToCimPass>::ConvertLinalgToCimBase;
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<cim::CimDialect>();
    // registry.insert<LLVM::LLVMDialect>();
  }
  void runOnOperation() final {
    ConversionTarget target(getContext());
    target.addLegalDialect<cim::CimDialect>();
    // target.addLegalDialect<LLVM::LLVMDialect>();
    // LLVMTypeConverter converter(&getContext());
    RewritePatternSet patterns(&getContext());
    patterns.add<MatmulOpPat>(&getContext());
    // arith::populateArithToLLVMConversionPatterns(converter, patterns);
    if(failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      signalPassFailure();
  }

};

std::unique_ptr<mlir::Pass> cim::createConvertLinalgToCimPass(ConvertLinalgToCimOptions options) {
  return std::make_unique<ConvertLinalgToCimPass>(options);
}
