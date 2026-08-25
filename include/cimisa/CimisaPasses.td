// #ifndef CIMISA_PASSES_TD
// #define CIMISA_PASSES_TD

include "mlir/Pass/PassBase.td"

def ConvertCimToCimisa : Pass<"convert-cim-to-cimisa", "mlir::ModuleOp"> {
  let summary = "Convert cim to cimisa";
  let constructor = "cimisa::createConvertCimToCimisaPass()";
  let options = [
    // 代码里的名字 命令行的名字 类型    默认值   帮助
    Option<"name", "name", "std::string", "", "help">
  ];
}

def SplitCimisaHostDevice : Pass<"split-cimisa-host-device", "mlir::ModuleOp"> {
  let summary = "Split host IR and cimisa device IR into two MLIR files";
  let constructor = "cimisa::createSplitCimisaHostDevicePass()";
  let options = [
    // Option<"deviceModuleName", "device-module-name", "std::string",
    //        "\"cimisa_device\"",
    //        "Name of the extracted device module">,
    // Option<"kernelName", "kernel-name", "std::string",
    //        "",
    //        "Only split the named kernel; empty means split all cimisa ops">
    Option<"action", "action", "std::string",
           "\"outline\"",
           "Action mode: 'outline' to encapsulate custom ops, 'split' to dump isolated IR files">,
    Option<"hostOutputFile", "host-output-file", "std::string",
           "\"host.mlir\"",
           "Path to write the host MLIR file">,
    Option<"deviceOutputFile", "device-output-file", "std::string",
           "\"device.mlir\"",
           "Path to write the device MLIR file">
  ];
}
def EmitCimisaBinary : Pass<"emit-cimisa-binary", "mlir::ModuleOp"> {
  let summary = "Emit cimisa GEMV ops to opcode packets with shape metadata";
  let constructor = "cimisa::createEmitCimisaBinaryPass()";
  let options = [
    Option<"outputFile", "output-file", "std::string",
           "",
           "Path to write the binary/opcode stream">,
    Option<"emitHex", "emit-hex", "bool",
           "false",
           "Emit opcode words in hex text instead of raw bytes">
  ];
}

def ConvertCimisaToRuntimeCall : Pass<"convert-cimisa-to-runtime-call"> {
  let summary = "Rewrite cimisa.gemv to runtime calls";
  let constructor = "cimisa::createConvertCimisaToRuntimeCallPass()";
}

def ConvertLinalgToRuntimeCall
  : Pass<"convert-linalg-to-runtime-call", "mlir::ModuleOp"> {
  let summary = "Lower bufferized linalg.matmul GEMV-like ops to runtime bridge calls";
  let constructor = "cimisa::createConvertLinalgToRuntimeCallPass()";
}


// #endif