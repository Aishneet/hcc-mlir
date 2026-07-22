#define GEN_PASS_DEF_EMITCIMISABINARY
#include "cimisa/CimisaPasses.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include "cimisa/CimisaDialect.h"
#include "cimisa/CimisaOps.h"

#include <cstdint>
#include <string>

using namespace mlir;
using namespace cimisa;

namespace {

/// The device module is tagged with this attribute.
static constexpr const char *kDeviceAttrName = "cimisa.device";

/// Find the module that contains the device kernels.
///
/// If no explicit device module exists, fall back to the root module.
static ModuleOp findDeviceModule(ModuleOp root) {
  ModuleOp found;

  root.walk([&](ModuleOp mod) {
    if (mod->hasAttr(kDeviceAttrName)) {
      found = mod;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });

  return found ? found : root;
}

/// Emit a simple LLVM IR function signature using pointer arguments.
///
/// This is only a symbolic wrapper for now. It is useful for keeping the
/// generated interface visible while the execution path is being debugged.
static void emitLlPtrList(llvm::raw_ostream &os,
                          unsigned count,
                          StringRef prefix) {
  for (unsigned i = 0; i < count; ++i) {
    if (i)
      os << ", ";
    os << "ptr " << prefix << i;
  }
}

/// Emit a tiny AArch64 assembly kernel stub.
///
/// This is the important part for your current setup:
/// - the kernel is emitted into `.text`,
/// - the custom opcode is inserted using `.inst`,
/// - x0/x1/x2 are already the ABI argument registers, so the caller passes:
///   x0 = ivs
///   x1 = ims
///   x2 = ovs
///
/// For now, the dimensions are hardcoded here so you can tell gem5 the values
/// before running. Later, these can be threaded into the instruction encoding.
static void emitAsmKernel(llvm::raw_ostream &os,
                          StringRef kernelName,
                          uint32_t opcode,
                          uint32_t m,
                          uint32_t k,
                          uint32_t n) {
  os << ".text\n";
  os << ".p2align 2\n";
  os << ".global " << kernelName << "\n";
  os << ".type " << kernelName << ", %function\n";
  os << kernelName << ":\n";

  os << "  // GEMV dimensions for this run:\n";
  os << "  //   M = " << m << "\n";
  os << "  //   K = " << k << "\n";
  os << "  //   N = " << n << "\n";
  os << "  // ABI registers:\n";
  os << "  //   x0 = ivs\n";
  os << "  //   x1 = ims\n";
  os << "  //   x2 = ovs\n";

  // This puts the custom opcode directly into the instruction stream.
  // That is the key change compared to writing the opcode as raw data.
  os << "  .inst " << llvm::format_hex(opcode, 10) << "\n";

  // Return to the caller after the custom instruction executes.
  os << "  ret\n";
  os << ".size " << kernelName << ", .-" << kernelName << "\n\n";
}

struct EmitCimisaBinaryPass
    : public cimisa::impl::EmitCimisaBinaryBase<EmitCimisaBinaryPass> {
  using Base = cimisa::impl::EmitCimisaBinaryBase<EmitCimisaBinaryPass>;
  using Base::Base;

  void runOnOperation() override {
    ModuleOp root = getOperation();
    ModuleOp deviceModule = findDeviceModule(root);

    if (!deviceModule) {
      root.emitError() << "failed to find cimisa device module";
      signalPassFailure();
      return;
    }

    // The pass output path is the base name you pass into the pipeline.
    // We use it for the LLVM wrapper and for the assembly stub.
    std::string outFileStr = static_cast<std::string>(outputFile);
    std::string outPath = outFileStr.empty() ? "cimisa.bin" : outFileStr;

    // Custom opcode that you and gem5 are using for the GEMV instruction.
    static constexpr uint32_t kGemvOpcode = 0xD4500440;

    // Temporary hardcoded dimensions.
    // Change these before each run until the ISA carries the values directly.
    // The current order is M, K, N.
    static constexpr uint32_t kGemvM = 1;
    static constexpr uint32_t kGemvK = 3072;
    static constexpr uint32_t kGemvN = 768;

    // Collect all device kernels tagged with the cimisa device attribute.
    SmallVector<func::FuncOp, 16> kernels;
    deviceModule.walk([&](func::FuncOp func) {
      if (func->hasAttr(kDeviceAttrName))
        kernels.push_back(func);
    });

    if (kernels.empty()) {
      root.emitError() << "no device kernels found in device module";
      signalPassFailure();
      return;
    }

    // ----------------------------------------------------------------------
    // 1) Emit a small LLVM IR wrapper file.
    // ----------------------------------------------------------------------
    //
    // This file is not the custom instruction itself.
    // It is just a symbolic wrapper that mirrors the device kernels so the
    // generated interface is visible while you are debugging the pipeline.
    std::string llPath = outPath + ".ll";
    {
      std::error_code ec;
      llvm::raw_fd_ostream llOS(llPath, ec, llvm::sys::fs::OF_Text);
      if (ec) {
        root.emitError() << "cannot open llvm wrapper file: " << llPath
                         << " : " << ec.message();
        signalPassFailure();
        return;
      }

      llOS << "; ModuleID = 'cimisa_device_wrappers'\n";
      llOS << "source_filename = \"cimisa_device_wrappers\"\n\n";
      llOS << "; Generated wrapper functions for device kernels.\n";
      llOS << "; These wrappers are symbolic and only mirror the signature.\n";
      llOS << "; The real execution path is the emitted AArch64 assembly stub.\n\n";

      unsigned kernelIdx = 0;
      for (func::FuncOp func : kernels) {
        StringRef symName = func.getSymName();
        FunctionType fnType = func.getFunctionType();

        unsigned numInputs = fnType.getInputs().size();
        unsigned numResults = fnType.getResults().size();

        llOS << "define void @" << symName << "(";
        emitLlPtrList(llOS, numInputs, "%arg");
        if (numResults > 0) {
          if (numInputs)
            llOS << ", ";
          emitLlPtrList(llOS, numResults, "%res");
        }
        llOS << ") {\n";
        llOS << "  ; kernel id = " << kernelIdx << "\n";
        llOS << "  ; This wrapper is only for structure/debugging.\n";
        llOS << "  ; The custom opcode is emitted in the assembly stub.\n";
        llOS << "  ret void\n";
        llOS << "}\n\n";

        ++kernelIdx;
      }

      llOS.flush();
    }

    llvm::outs() << "[EmitCimisaBinary] wrote LLVM wrapper to "
                 << llPath << "\n";

    // ----------------------------------------------------------------------
    // 2) Emit the real executable-side assembly stub.
    // ----------------------------------------------------------------------
    //
    // This is the important output for the current stage:
    // - .text section
    // - .inst 0xD4500440 inside the instruction stream
    // - function symbol for linking into the final executable
    //
    // The assembler will turn this into code, not data.
    std::string asmPath = outPath + ".S";
    {
      std::error_code ec;
      llvm::raw_fd_ostream asmOS(asmPath, ec, llvm::sys::fs::OF_Text);
      if (ec) {
        root.emitError() << "cannot open assembly output file: " << asmPath
                         << " : " << ec.message();
        signalPassFailure();
        return;
      }

      asmOS << "// Auto-generated CIMISA assembly stubs\n";
      asmOS << "// The instruction below is placed in .text via .inst\n";
      asmOS << "// GEMV dimensions for this run are hardcoded for now\n\n";

      unsigned kernelIdx = 0;
      for (func::FuncOp func : kernels) {
        (void)func;
        std::string symName = "kernel" + std::to_string(kernelIdx);

        // Emit one stub per kernel. You can rename this to match your expected
        // exported symbol naming if needed.
        emitAsmKernel(asmOS,
                      symName,
                      kGemvOpcode,
                      kGemvM,
                      kGemvK,
                      kGemvN);

        llvm::outs() << "[EmitCimisaBinary] emitted .inst opcode for "
                     << symName << " (M=" << kGemvM
                     << ", K=" << kGemvK
                     << ", N=" << kGemvN << ")\n";

        ++kernelIdx;
      }

      asmOS.flush();
    }

    llvm::outs() << "[EmitCimisaBinary] wrote AArch64 assembly stub to "
                 << asmPath << "\n";
  }
};

} // namespace

std::unique_ptr<mlir::Pass>
cimisa::createEmitCimisaBinaryPass(EmitCimisaBinaryOptions options) {
  return std::make_unique<EmitCimisaBinaryPass>(options);
}