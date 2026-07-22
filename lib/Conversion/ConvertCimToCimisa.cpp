#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "cim/CimDialect.h"
#include "cim/CimOps.h"

#include "cimisa/CimisaDialect.h"
#include "cimisa/CimisaOps.h"

#define GEN_PASS_DEF_CONVERTCIMTOCIMISA
#include "cim/CimPasses.h"
#include "cimisa/CimisaPasses.h"

using namespace mlir;
using namespace cim;
using namespace cimisa;

// cim.gemv -> cimisa.gemv
struct GemvOpPat : public OpRewritePattern<cim::GemvOp> {
  using OpRewritePattern<cim::GemvOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(cim::GemvOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Value A = op.getA();
    Value B = op.getB();

    Type resultType = op.getOutput().getType();

    auto newOp = rewriter.create<cimisa::GemvOp>(
        loc,
        TypeRange{resultType},
        ValueRange{A, B});

    rewriter.replaceOp(op, newOp.getResult());
    return success();
  }
};

struct ConvertCimToCimisaPass
    : public cimisa::impl::ConvertCimToCimisaBase<ConvertCimToCimisaPass> {
  using cimisa::impl::ConvertCimToCimisaBase<
      ConvertCimToCimisaPass>::ConvertCimToCimisaBase;

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<cimisa::CimisaDialect>();
  }

  void runOnOperation() final {
    RewritePatternSet patterns(&getContext());
    patterns.add<GemvOpPat>(&getContext());

    if (failed(mlir::applyPatternsGreedily(getOperation(),
                                            std::move(patterns)))) {
      signalPassFailure();
      return;
    }
  }
};

std::unique_ptr<mlir::Pass>
cimisa::createConvertCimToCimisaPass(ConvertCimToCimisaOptions options) {
  return std::make_unique<ConvertCimToCimisaPass>(options);
}