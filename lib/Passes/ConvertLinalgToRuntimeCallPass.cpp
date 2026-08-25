//Phase-1 Just for GEMV!
#include "cimisa/CimisaPasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <cctype>
#include <memory>
#include <string>

using namespace mlir;

namespace cimisa {

#define GEN_PASS_DEF_CONVERTLINALGTORUNTIMECALL
#include "cimisa/CimisaPasses.h.inc"

namespace {

static constexpr const char *kRuntimeGemvName =
    "__npupimsim_pim_gemv_f32";

//===----------------------------------------------------------------------===//
// Utility
//===----------------------------------------------------------------------===//

static std::string sanitizeTypeName(mlir::Type type) {
  std::string result;
  llvm::raw_string_ostream os(result);
  type.print(os);
  os.flush();

  for (char &ch : result) {
    unsigned char uch = static_cast<unsigned char>(ch);
    if (!std::isalnum(uch))
      ch = '_';
  }

  return result;
}

static std::string makeBridgeName(Value lhs, Value rhs, Value out) {
  return "__npupimsim_bridge_" +
         sanitizeTypeName(lhs.getType()) + "_" +
         sanitizeTypeName(rhs.getType()) + "_" +
         sanitizeTypeName(out.getType());
}

//===----------------------------------------------------------------------===//
// Match
//
// We target:
//
//     lhs : 1 x K
//     rhs : K x N
//     out : 1 x N
//
// which corresponds to:
//
//     y = x * A
//
// where:
//     x = lhs
//     A = rhs
//     y = out
//
// Runtime arguments:
//
//     A_ptr, x_ptr, y_ptr, K, N
//
//===----------------------------------------------------------------------===//

static LogicalResult checkGemvConstraints(
    Value lhs,
    Value rhs,
    Value out,
    int64_t &k,
    int64_t &n) {

  auto lhsType = dyn_cast<MemRefType>(lhs.getType());
  auto rhsType = dyn_cast<MemRefType>(rhs.getType());
  auto outType = dyn_cast<MemRefType>(out.getType());

  if (!lhsType || !rhsType || !outType)
    return failure();

  if (!lhsType.hasStaticShape() ||
      !rhsType.hasStaticShape() ||
      !outType.hasStaticShape())
    return failure();

  if (lhsType.getRank() != 2 ||
      rhsType.getRank() != 2 ||
      outType.getRank() != 2)
    return failure();

  // The runtime receives raw base pointers and therefore does not know
  // about arbitrary memref layouts/strides.
  if (!lhsType.getLayout().isIdentity() ||
      !rhsType.getLayout().isIdentity() ||
      !outType.getLayout().isIdentity())
    return failure();

  // Expected:
  //
  //     lhs = 1 x K
  //     rhs = K x N
  //     out = 1 x N
  //

  if (lhsType.getDimSize(0) != 1)
    return failure();

  if (rhsType.getDimSize(0) != lhsType.getDimSize(1))
    return failure();

  if (outType.getDimSize(0) != 1)
    return failure();

  if (outType.getDimSize(1) != rhsType.getDimSize(1))
    return failure();

  k = lhsType.getDimSize(1);
  n = rhsType.getDimSize(1);

  return success();
}

//===----------------------------------------------------------------------===//
// MemRef -> raw pointer
//
// We keep memrefs at the bridge boundary and extract the underlying pointer
// immediately before the runtime call.
//===----------------------------------------------------------------------===//

static Value extractRawPointer(
    Location loc,
    Value memref,
    OpBuilder &builder) {

  Value ptrAsIndex =
      builder.create<memref::ExtractAlignedPointerAsIndexOp>(
          loc, memref);

  Value ptrAsI64 =
      builder.create<arith::IndexCastOp>(
          loc,
          builder.getI64Type(),
          ptrAsIndex);

  auto ptrType =
      LLVM::LLVMPointerType::get(builder.getContext());

  return builder.create<LLVM::IntToPtrOp>(
      loc,
      ptrType,
      ptrAsI64);
}

//===----------------------------------------------------------------------===//
// External runtime declaration
//
// ABI:
//
//   int __npupimsim_pim_gemv_f32(
//       const float *A,
//       const float *x,
//       float *y,
//       uint32_t K,
//       uint32_t N);
//
// We create the external symbol directly in the LLVM dialect so it remains
// an external symbol when the module is lowered to LLVM IR.
//===----------------------------------------------------------------------===//

static LLVM::LLVMFuncOp getOrCreateExternalFunc(
    ModuleOp module,
    OpBuilder &builder,
    StringRef name) {

  if (auto existing =
          module.lookupSymbol<LLVM::LLVMFuncOp>(name)) {
    return existing;
  }

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());

  MLIRContext *ctx = builder.getContext();

  auto ptrType =
      LLVM::LLVMPointerType::get(ctx);

  auto i32Type =
      IntegerType::get(ctx, 32);

  SmallVector<Type> inputs = {
      ptrType,  // A
      ptrType,  // x
      ptrType,  // y
      i32Type,  // K
      i32Type   // N
  };

  auto llvmFnType =
      LLVM::LLVMFunctionType::get(
          i32Type,
          inputs,
          /*isVarArg=*/false);

  // Do NOT mark this private.
  //
  // The symbol is supplied by npupimsim_accel.o at link time.
  auto func =
      builder.create<LLVM::LLVMFuncOp>(
          module.getLoc(),
          name,
          llvmFnType);

  return func;
}

//===----------------------------------------------------------------------===//
// Bridge
//
// Bridge signature:
//
//   (memref<1xKxf32>,
//    memref<KxNxf32>,
//    memref<1xNxf32>) -> i32
//
// Inside:
//
//   rhs pointer   -> A
//   lhs pointer   -> x
//   out pointer   -> y
//
// Then:
//
//   __npupimsim_pim_gemv_f32(A, x, y, K, N)
//===----------------------------------------------------------------------===//

static func::FuncOp getOrCreateBridgeFunc(
    ModuleOp module,
    OpBuilder &builder,
    StringRef bridgeName,
    FunctionType bridgeType,
    int64_t k,
    int64_t n) {

  if (auto existing =
          module.lookupSymbol<func::FuncOp>(bridgeName)) {
    return existing;
  }

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());

  auto bridge =
      builder.create<func::FuncOp>(
          module.getLoc(),
          bridgeName,
          bridgeType);

  bridge.setPrivate();

  Block *entry = bridge.addEntryBlock();

  OpBuilder bodyBuilder =
      OpBuilder::atBlockBegin(entry);

  Location loc = module.getLoc();

  // External runtime.
  auto runtimeDecl =
      getOrCreateExternalFunc(
          module,
          bodyBuilder,
          kRuntimeGemvName);

  // Bridge arguments:
  //
  // arg0 = lhs = activation = 1xK
  // arg1 = rhs = weight     = KxN
  // arg2 = out = result     = 1xN

  Value xPtr =
      extractRawPointer(
          loc,
          entry->getArgument(0),
          bodyBuilder);

  Value aPtr =
      extractRawPointer(
          loc,
          entry->getArgument(1),
          bodyBuilder);

  Value yPtr =
      extractRawPointer(
          loc,
          entry->getArgument(2),
          bodyBuilder);

  Value cK =
      bodyBuilder.create<arith::ConstantIntOp>(
          loc,
          k,
          32);

  Value cN =
      bodyBuilder.create<arith::ConstantIntOp>(
          loc,
          n,
          32);

  // IMPORTANT:
  //
  // Runtime contract is:
  //
  //     y = x * A
  //
  // therefore:
  //
  //     A_ptr = rhs
  //     x_ptr = lhs
  //     y_ptr = out
  //

  auto call =
      bodyBuilder.create<LLVM::CallOp>(
          loc,
          TypeRange{bodyBuilder.getI32Type()},
          SymbolRefAttr::get(runtimeDecl),
          ValueRange{
              aPtr,
              xPtr,
              yPtr,
              cK,
              cN});

  bodyBuilder.create<func::ReturnOp>(
      loc,
      call.getResult());

  return bridge;
}

//===----------------------------------------------------------------------===//
// linalg.matmul -> runtime bridge
//===----------------------------------------------------------------------===//

struct MatmulOpPat
    : public OpRewritePattern<linalg::MatmulOp> {

  using OpRewritePattern<
      linalg::MatmulOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(
      linalg::MatmulOp op,
      PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();

    // We want bufferized destination-style matmul.
    if (op.getInputs().size() < 2)
      return failure();

    if (op.getOutputs().empty())
      return failure();

    if (op->getNumResults() != 0)
      return failure();

    Value lhs = op.getInputs()[0];
    Value rhs = op.getInputs()[1];
    Value out = op.getOutputs()[0];

    int64_t k = 0;
    int64_t n = 0;

    if (failed(
            checkGemvConstraints(
                lhs,
                rhs,
                out,
                k,
                n))) {
      return failure();
    }

    ModuleOp module =
        op->getParentOfType<ModuleOp>();

    if (!module)
      return failure();

    mlir::Type i32 =
        rewriter.getI32Type();

    SmallVector<mlir::Type> bridgeInputs = {
        lhs.getType(),
        rhs.getType(),
        out.getType()
    };

    SmallVector<mlir::Type> bridgeResults = {
        i32
    };

    auto bridgeType =
        rewriter.getFunctionType(
            bridgeInputs,
            bridgeResults);

    std::string bridgeName =
        makeBridgeName(
            lhs,
            rhs,
            out);

    OpBuilder moduleBuilder(
        module.getBodyRegion());

    auto bridge =
        getOrCreateBridgeFunc(
            module,
            moduleBuilder,
            bridgeName,
            bridgeType,
            k,
            n);

    rewriter.setInsertionPoint(op);

    (void)rewriter.create<func::CallOp>(
        loc,
        bridge,
        ValueRange{
            lhs,
            rhs,
            out});

    rewriter.eraseOp(op);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

struct ConvertLinalgToRuntimeCallPass final
    : public impl::ConvertLinalgToRuntimeCallBase<
          ConvertLinalgToRuntimeCallPass> {

  using Base =
      impl::ConvertLinalgToRuntimeCallBase<
          ConvertLinalgToRuntimeCallPass>;

  using Base::Base;

  void getDependentDialects(
      DialectRegistry &registry) const override {

    registry.insert<
        arith::ArithDialect,
        func::FuncDialect,
        linalg::LinalgDialect,
        memref::MemRefDialect,
        LLVM::LLVMDialect>();
  }

  void runOnOperation() override {

    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();

    RewritePatternSet patterns(ctx);

    patterns.add<MatmulOpPat>(ctx);

    if (failed(
            applyPatternsGreedily(
                module,
                std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace

std::unique_ptr<mlir::Pass>
createConvertLinalgToRuntimeCallPass() {
  return std::make_unique<
      ConvertLinalgToRuntimeCallPass>();
}

} // namespace cimisa