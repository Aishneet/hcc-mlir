#ifndef CIM_PASSES_TD
#define CIM_PASSES_TD

include "mlir/Pass/PassBase.td"

def ConvertLinalgToCim : Pass<"convert-linalg-to-cim"> {
  let summary = "Convert linalg To cim";
  let constructor = "cim::createConvertLinalgToCimPass()";
  let options = [
    // 代码里的名字 命令行的名字 类型    默认值   帮助
    Option<"name", "name", "std::string", "", "help">
  ];
}
// def ConvertCimToBlock : Pass<"convert-cim-to-block"> {
//   let summary = "Convert cim To block";
//   let constructor = "cim::createConvertCimToBlockPass()";
//   let options = [
//     // 代码里的名字 命令行的名字 类型    默认值   帮助
//     Option<"name", "name", "std::string", "", "help">
//   ];
// }
// def DCE : Pass<"cim-dce", "func::FuncOp"> {
//   let summary = "dce";
//   let constructor = "cim::createDCEPass()";
// }

#endif
