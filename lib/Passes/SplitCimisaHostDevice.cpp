#define GEN_PASS_DEF_SPLITCIMISAHOSTDEVICE
#include "cimisa/CimisaPasses.h"

#include "cimisa/CimisaDialect.h"
#include "cimisa/CimisaOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/FileSystem.h"

using namespace mlir;
using namespace cimisa;

namespace {

static constexpr const char *kDeviceAttrName = "cimisa.device";

static bool isDeviceFunc(func::FuncOp func) {
  return func->hasAttr(kDeviceAttrName);
}

struct SplitCimisaHostDevicePass
    : public cimisa::impl::SplitCimisaHostDeviceBase<SplitCimisaHostDevicePass> {
  using Base =
      cimisa::impl::SplitCimisaHostDeviceBase<SplitCimisaHostDevicePass>;
  using Base::Base;

  void runOnOperation() override {
    ModuleOp root = getOperation();
    MLIRContext *ctx = &getContext();
    OpBuilder builder(ctx);


    // PHASE 1: Outline Mode (Runs BEFORE bufferization on Tensor level)
  if (action == "outline") {
    SmallVector<cimisa::GemvOp, 4> gemvOps;
    root.walk([&](cimisa::GemvOp op) {
    gemvOps.push_back(op);
  });

  unsigned kernelIdx = 0;
  for (cimisa::GemvOp gemv : gemvOps) {
    ModuleOp parentModule = gemv->getParentOfType<ModuleOp>();
    Location loc = gemv.getLoc();

    Value A = gemv.getA();
    Value B = gemv.getB();

    Type aType = A.getType();
    Type bType = B.getType();

    SmallVector<Type, 1> resultTypes;
    if (gemv->getNumResults() > 0) {
      resultTypes.push_back(gemv->getResult(0).getType());
    }

    std::string kernelNameStr = "kernel" + std::to_string(kernelIdx);
    ++kernelIdx;

    // Keep the tensor-level ABI here: the op is still result-based.
    // The memref ABI (C, A, B) is handled after bufferization / in runtime.c.
    auto fnType = builder.getFunctionType({aType, bType}, resultTypes);

    func::FuncOp kernelDef;
    {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(parentModule.getBody());
      kernelDef = builder.create<func::FuncOp>(loc, kernelNameStr, fnType);

      kernelDef->setAttr(kDeviceAttrName, builder.getUnitAttr());

      Block *entryBlock = kernelDef.addEntryBlock();
      OpBuilder bodyBuilder = OpBuilder::atBlockBegin(entryBlock);

      auto deviceGemv = bodyBuilder.create<cimisa::GemvOp>(
          loc,
          resultTypes,
          ValueRange{entryBlock->getArgument(0), entryBlock->getArgument(1)});

      if (gemv->getNumResults() > 0) {
        bodyBuilder.create<func::ReturnOp>(loc, deviceGemv.getResult());
      } else {
        bodyBuilder.create<func::ReturnOp>(loc);
      }
    }

    {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPoint(gemv);

      auto call = builder.create<func::CallOp>(
          loc, kernelNameStr, resultTypes, ValueRange{A, B});

      if (gemv->getNumResults() > 0) {
        gemv.getResult().replaceAllUsesWith(call.getResult(0));
      }

      gemv.erase();
    }
  }

  llvm::outs() << "[SplitCimisaHostDevice] PHASE 1: Outlined custom ops into standard func boundaries.\n";
  return;
}

    // if (action == "outline") {
    //   SmallVector<cimisa::GemvOp, 4> gemvOps;
    //   root.walk([&](cimisa::GemvOp op) {
    //     gemvOps.push_back(op);
    //   });

    //   unsigned kernelIdx = 0;
    //   for (cimisa::GemvOp gemv : gemvOps) {
    //     ModuleOp parentModule = gemv->getParentOfType<ModuleOp>();
    //     Location loc = gemv.getLoc();

    //     Value A = gemv.getA();
    //     Value B = gemv.getB();

    //     Type aType = A.getType();
    //     Type bType = B.getType();
        
    //     SmallVector<Type, 1> resultTypes;
    //     if (gemv->getNumResults() > 0) {
    //       resultTypes.push_back(gemv->getResult(0).getType());
    //     }

    //     std::string kernelNameStr = "kernel" + std::to_string(kernelIdx);
    //     ++kernelIdx;

    //     // Generate high-level standard function type signature using Tensor types
    //     auto fnType = builder.getFunctionType({aType, bType}, resultTypes);

    //     func::FuncOp kernelDef;
    //     {
    //       OpBuilder::InsertionGuard guard(builder);
    //       builder.setInsertionPointToStart(parentModule.getBody());
    //       kernelDef = builder.create<func::FuncOp>(loc, kernelNameStr, fnType);

    //       // Tag with device attribute so Phase 2 can track it down later
    //       kernelDef->setAttr(kDeviceAttrName, builder.getUnitAttr());

    //       Block *entryBlock = kernelDef.addEntryBlock();
    //       OpBuilder bodyBuilder = OpBuilder::atBlockBegin(entryBlock);

    //       // Build inside the standard func scope with exactly 2 parameters
    //       auto deviceGemv = bodyBuilder.create<cimisa::GemvOp>(
    //           loc, 
    //           resultTypes, 
    //           ValueRange{entryBlock->getArgument(0), entryBlock->getArgument(1)});

    //       if (gemv->getNumResults() > 0) {
    //         bodyBuilder.create<func::ReturnOp>(loc, deviceGemv.getResult());
    //       } else {
    //         bodyBuilder.create<func::ReturnOp>(loc);
    //       }
    //     }

    //     {
    //       OpBuilder::InsertionGuard guard(builder);
    //       builder.setInsertionPoint(gemv);

    //       // Replace the original high-level op with a standard function call
    //       auto call = builder.create<func::CallOp>(
    //           loc, kernelNameStr, resultTypes, ValueRange{A, B});
          
    //       if (gemv->getNumResults() > 0) {
    //         gemv.getResult().replaceAllUsesWith(call.getResult(0));
    //       }
          
    //       gemv.erase();
    //     }
    //   }
    //   llvm::outs() << "[SplitCimisaHostDevice] PHASE 1: Outlined custom ops into standard func boundaries.\n";
    //   return; // Early exit for outline mode, do not write files yet
    // }

    // PHASE 2: Split Mode (Runs AFTER bufferization on MemRef level)
   
    if (action == "split") {
      auto hostModule = ModuleOp::create(root.getLoc());
      auto deviceModule = ModuleOp::create(root.getLoc());

      // 1) Populate private function declarations for device kernels into Host
      root.walk([&](func::FuncOp func) {
        if (!isDeviceFunc(func))
          return;

        std::string symName = func.getSymName().str();
        FunctionType fnType = func.getFunctionType();

        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToEnd(hostModule.getBody());

        auto decl = builder.create<func::FuncOp>(func.getLoc(), symName, fnType);
        decl.setPrivate();
      });

      // 2) Physically isolate operations based on device attributes.
      //    All global constants are explicitly routed ONLY to the Host module.
      for (Operation &op : root.getBody()->getOperations()) {
        if (op.hasTrait<OpTrait::IsTerminator>())
          continue;

        if (auto funcOp = dyn_cast<func::FuncOp>(&op)) {
          Operation *clonedFunc = funcOp.clone();
          if (isDeviceFunc(funcOp)) {
            deviceModule.push_back(clonedFunc);
          } else {
            hostModule.push_back(clonedFunc);
          }
        } else {
          // Send memory metadata and globals exclusively to the Host module
          hostModule.push_back(op.clone());
        }
      }

      // 3) Flush and dump out host.mlir
      {
        std::error_code ec;
        llvm::raw_fd_ostream hostOS(hostOutputFile, ec, llvm::sys::fs::OF_None);
        if (ec) {
          root.emitError() << "cannot open host output file: " << hostOutputFile
                           << " : " << ec.message();
          signalPassFailure();
          return;
        }
        hostModule.print(hostOS);
        hostOS << "\n";
      }

      // 4) Flush and dump out device.mlir
      {
        std::error_code ec;
        llvm::raw_fd_ostream deviceOS(deviceOutputFile, ec, llvm::sys::fs::OF_None);
        if (ec) {
          root.emitError() << "cannot open device output file: " << deviceOutputFile
                           << " : " << ec.message();
          signalPassFailure();
          return;
        }
        deviceModule.print(deviceOS);
        deviceOS << "\n";
      }

      llvm::outs() << "[SplitCimisaHostDevice] PHASE 2: Separated modules successfully.\n";
      llvm::outs() << "[SplitCimisaHostDevice] wrote host MLIR to " << hostOutputFile << "\n";
      llvm::outs() << "[SplitCimisaHostDevice] wrote device MLIR to " << deviceOutputFile << "\n";
      return;
    }

    root.emitError() << "unknown pass action mode: " << action << ". Choose 'outline' or 'split'.";
    signalPassFailure();
  }
};

} // namespace

std::unique_ptr<mlir::Pass>
cimisa::createSplitCimisaHostDevicePass(SplitCimisaHostDeviceOptions options) {
  return std::make_unique<SplitCimisaHostDevicePass>(options);
}