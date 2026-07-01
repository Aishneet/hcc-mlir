#include "hcc/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/Pass.h"

#include <optional>

using namespace mlir;

namespace hcc {
namespace {

static RankedTensorType getRankedTensor(Value v) {
  return dyn_cast<RankedTensorType>(v.getType());
}

static bool isShape(RankedTensorType t, ArrayRef<int64_t> shape) {
  return t && t.hasRank() && t.getShape() == shape;
}

static bool isQkvOrOutProjMatmul(Operation *op) {
  auto matmul = dyn_cast<linalg::MatmulOp>(op);
  if (!matmul || matmul->getNumOperands() < 3)
    return false;

  auto lhsTy = getRankedTensor(matmul->getOperand(0));
  auto rhsTy = getRankedTensor(matmul->getOperand(1));
  auto outTy = getRankedTensor(matmul->getOperand(2));

  return isShape(lhsTy, {1, 768}) &&
         isShape(rhsTy, {768, 768}) &&
         isShape(outTy, {1, 768});
}

static bool isFfnUpProjMatmul(Operation *op) {
  auto matmul = dyn_cast<linalg::MatmulOp>(op);
  if (!matmul || matmul->getNumOperands() < 3)
    return false;

  auto lhsTy = getRankedTensor(matmul->getOperand(0));
  auto rhsTy = getRankedTensor(matmul->getOperand(1));
  auto outTy = getRankedTensor(matmul->getOperand(2));

  return isShape(lhsTy, {1, 768}) &&
         isShape(rhsTy, {768, 3072}) &&
         isShape(outTy, {1, 3072});
}

static bool isAttentionScoreBatchMatmul(Operation *op) {
  auto bmm = dyn_cast<linalg::BatchMatmulOp>(op);
  if (!bmm || bmm->getNumOperands() < 3)
    return false;

  auto lhsTy = getRankedTensor(bmm->getOperand(0));
  auto rhsTy = getRankedTensor(bmm->getOperand(1));
  auto outTy = getRankedTensor(bmm->getOperand(2));

  return isShape(lhsTy, {12, 1, 64}) &&
         isShape(rhsTy, {12, 64, 1024}) &&
         isShape(outTy, {12, 1, 1024});
}

static bool isAttentionContextBatchMatmul(Operation *op) {
  auto bmm = dyn_cast<linalg::BatchMatmulOp>(op);
  if (!bmm || bmm->getNumOperands() < 3)
    return false;

  auto lhsTy = getRankedTensor(bmm->getOperand(0));
  auto rhsTy = getRankedTensor(bmm->getOperand(1));
  auto outTy = getRankedTensor(bmm->getOperand(2));

  return isShape(lhsTy, {12, 1, 1024}) &&
         isShape(rhsTy, {12, 1024, 64}) &&
         isShape(outTy, {12, 1, 64});
}

static bool isSupportedInsideGpuAttention(Operation *op) {
  if (isa<linalg::BatchMatmulOp, linalg::GenericOp, linalg::FillOp>(op))
    return true;

  if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp,
          tensor::ExtractSliceOp, tensor::InsertSliceOp,
          tensor::EmptyOp, tensor::CastOp>(op))
    return true;

  if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
          arith::CmpFOp, arith::MaximumFOp, arith::MinimumFOp>(op))
    return true;

  if (isa<math::SqrtOp, math::TanhOp, math::ExpOp, math::RsqrtOp>(op))
    return true;

  return false;
}

struct MarkAttentionCoreGpuPass
    : public PassWrapper<MarkAttentionCoreGpuPass, OperationPass<func::FuncOp>> {

  StringRef getArgument() const final { return "mark-attention-core-gpu"; }
  StringRef getDescription() const final {
    return "Mark only the GPT attention core for GPU";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    Block &body = func.front();

    SmallVector<Operation *, 64> ops;
    for (Operation &op : body) {
      if (!isa<func::ReturnOp>(op))
        ops.push_back(&op);
    }

    std::optional<int> startIdx;
    std::optional<int> endIdx;

    for (int i = 0, e = (int)ops.size(); i < e; ++i) {
      if (isAttentionScoreBatchMatmul(ops[i])) {
        startIdx = i;
        continue;
      }
      if (startIdx && isAttentionContextBatchMatmul(ops[i])) {
        endIdx = i + 1;
        break;
      }
    }

    if (!startIdx || !endIdx || *startIdx >= *endIdx) {
      func.emitError() << "Could not find a valid attention-core region.";
      signalPassFailure();
      return;
    }

    // Ensure CPU-only matmuls are not inside the GPU region.
    for (int i = *startIdx; i < *endIdx; ++i) {
      if (isQkvOrOutProjMatmul(ops[i]) || isFfnUpProjMatmul(ops[i])) {
        ops[i]->emitError()
            << "CPU-only matmul was accidentally included in GPU region.";
        signalPassFailure();
        return;
      }
    }

    for (int i = *startIdx; i < *endIdx; ++i)
      ops[i]->setAttr("gpu_attention_core", UnitAttr::get(func.getContext()));

    func->setAttr("has_gpu_attention_core", UnitAttr::get(func.getContext()));
  }
};

struct VerifyAttentionCoreGpuPass
    : public PassWrapper<VerifyAttentionCoreGpuPass, OperationPass<func::FuncOp>> {

  StringRef getArgument() const final { return "verify-attention-core-gpu"; }
  StringRef getDescription() const final {
    return "Verify the GPT attention core partition";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    Block &body = func.front();

    SmallVector<Operation *, 64> ops;
    for (Operation &op : body) {
      if (!isa<func::ReturnOp>(op))
        ops.push_back(&op);
    }

    SmallVector<int, 16> marked;
    for (int i = 0, e = (int)ops.size(); i < e; ++i) {
      if (ops[i]->hasAttr("gpu_attention_core"))
        marked.push_back(i);
    }

    if (marked.empty()) {
      func.emitError() << "No ops were marked as GPU attention core.";
      signalPassFailure();
      return;
    }

    for (size_t i = 1; i < marked.size(); ++i) {
      if (marked[i] != marked[i - 1] + 1) {
        func.emitError() << "GPU attention-core region is not contiguous.";
        signalPassFailure();
        return;
      }
    }

    bool sawScore = false;
    bool sawContext = false;

    for (int idx : marked) {
      Operation *op = ops[idx];

      if (!isSupportedInsideGpuAttention(op)) {
        op->emitError() << "Unsupported op inside GPU attention core: "
                        << op->getName();
        signalPassFailure();
        return;
      }

      if (isAttentionScoreBatchMatmul(op))
        sawScore = true;
      if (isAttentionContextBatchMatmul(op))
        sawContext = true;

      if (isQkvOrOutProjMatmul(op) || isFfnUpProjMatmul(op)) {
        op->emitError() << "CPU-only matmul included in GPU attention core.";
        signalPassFailure();
        return;
      }
    }

    if (!sawScore || !sawContext) {
      func.emitError()
          << "GPU attention core must contain both attention batch_matmuls.";
      signalPassFailure();
      return;
    }
  }
};

} // namespace

std::unique_ptr<Pass> createMarkAttentionCoreGpuPass() {
  return std::make_unique<MarkAttentionCoreGpuPass>();
}

std::unique_ptr<Pass> createVerifyAttentionCoreGpuPass() {
  return std::make_unique<VerifyAttentionCoreGpuPass>();
}

void registerHCCPasses() {
  PassRegistration<MarkAttentionCoreGpuPass>();
  PassRegistration<VerifyAttentionCoreGpuPass>();
}

} // namespace hcc