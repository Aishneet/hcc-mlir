#define GEN_PASS_DEF_CONVERTCIMISATORUNTIMECALL
#include "cimisa/CimisaPasses.h"

#include "cimisa/CimisaDialect.h"
#include "cimisa/CimisaOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
// Include the official Bufferization Dialect C++ definitions
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace cimisa;

namespace {

struct ConvertCimisaToRuntimeCallPass
    : public cimisa::impl::ConvertCimisaToRuntimeCallBase<
          ConvertCimisaToRuntimeCallPass> {
  using Base =
      cimisa::impl::ConvertCimisaToRuntimeCallBase<
          ConvertCimisaToRuntimeCallPass>;
  using Base::Base;

  void runOnOperation() override {
    auto root = cast<ModuleOp>(getOperation());
    MLIRContext *ctx = &getContext();
    OpBuilder builder(ctx);

    SmallVector<cimisa::GemvOp, 16> gemvOps;
    root.walk([&](cimisa::GemvOp op) {
      gemvOps.push_back(op);
    });

    if (gemvOps.empty()) {
      llvm::outs() << "[ConvertCimisaToRuntimeCall] no cimisa.gemv found\n";
      return;
    }

    unsigned idx = 0;
    for (cimisa::GemvOp op : gemvOps) {
      auto parentFunc = op->template getParentOfType<func::FuncOp>();
      if (!parentFunc) {
        op.emitError() << "cimisa.gemv must be inside func.func";
        signalPassFailure();
        return;
      }

      std::string runtimeName =
          (llvm::Twine("cimisa_runtime_") + parentFunc.getSymName() + "_" +
           llvm::Twine(idx))
              .str();
      ++idx;

      // FIXED: Directly extract the complete, absolute function type signature 
      // from parentFunc to automatically preserve mismatched input/output shapes 
      // (e.g., 1x3072 inputs turning into 1x768 outputs).
      FunctionType fnType = parentFunc.getFunctionType();

      // Insert the external runtime function declaration
      {
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(root.getBody());

        if (!root.lookupSymbol<func::FuncOp>(runtimeName)) {
          auto decl =
              builder.create<func::FuncOp>(op.getLoc(), runtimeName, fnType);
          decl.setPrivate();
        }
      }

      // Trace upstream to capture the temporary bufferization::ToTensorOp nodes
      Value tensorA = op.getA();
      Value tensorB = op.getB();
      auto toTensorA = tensorA.getDefiningOp<bufferization::ToTensorOp>();
      auto toTensorB = tensorB.getDefiningOp<bufferization::ToTensorOp>();

      builder.setInsertionPoint(op);
      
      // FIXED: Propagate the exact, validated output type signatures from 
      // parentFunc.getResultTypes() to match the incoming func.return definitions.
      auto call = builder.create<func::CallOp>(
          op.getLoc(),
          runtimeName,
          parentFunc.getResultTypes(),
          parentFunc.getArguments());

      // Trace downstream to capture and eliminate the bufferization::ToBufferOp nodes.
      // Redirect all subsequent users (like returnOp) to consume the call result directly.
      Value gemvResult = op.getResult();
      for (OpOperand &use : llvm::make_early_inc_range(gemvResult.getUses())) {
        if (auto toBufferOp = dyn_cast<bufferization::ToBufferOp>(use.getOwner())) {
          toBufferOp.getResult().replaceAllUsesWith(call.getResult(0));
          toBufferOp->erase(); 
        }
      }

      // Stitch back any remaining scattered SSA dataflow users
      if (!gemvResult.use_empty()) {
        gemvResult.replaceAllUsesWith(call.getResult(0));
      }

      // Erase the primary custom hardware operation
      op.erase();

      // Clean up the isolated upstream to_tensor ops that no longer have any consumers
      if (toTensorA && toTensorA.getResult().use_empty())
        toTensorA->erase();
      if (toTensorB && toTensorB.getResult().use_empty())
        toTensorB->erase();

      llvm::outs() << "[ConvertCimisaToRuntimeCall] "
                   << parentFunc.getSymName() << " -> " << runtimeName
                   << "\n";
    }
  }
};

} // namespace

std::unique_ptr<mlir::Pass>
cimisa::createConvertCimisaToRuntimeCallPass() {
  return std::make_unique<ConvertCimisaToRuntimeCallPass>();
}