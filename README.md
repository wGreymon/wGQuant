# wGQuant

wGQuant 是一个个人开源模型量化工具，目标是提供清晰、易用、可验证的模型量化流程。

项目会先作为独立工具开发，优先验证量化流程、格式转换和推理正确性；在功能稳定后，核心能力将逐步接入 [wGCompiler](https://github.com/wGreymon/wGCompiler)，作为 compiler pipeline 中的量化模块。

## 项目目标

- 提供一个易用的模型量化工具。
- 支持两种输出类型：`bf16` 和 `int8`。
- 第一阶段聚焦 CNN 模型，后续预留 LLM 支持空间。
- 第一阶段优先支持 ONNX 输入，后续逐步支持 `safetensors` 和 PyTorch 相关格式。
- 支持校准数据，用于激活值量化所需的 calibration 流程。
- 使用 ONNX Runtime 验证量化后的模型可以正确推理。
- 为后续接入 wGCompiler 保留清晰的模型、权重和量化 metadata 边界。

## 当前范围

第一阶段只实现 CNN 模型量化，重点关注常见 CNN 算子和权重：

- `Conv`
- `Gemm` / `MatMul`
- `BatchNormalization`
- `Relu`
- Pooling 类算子

第一阶段暂不实现 LLM 量化，但设计上会避免和 LLM 支持冲突。LLM 相关输入格式和量化方法会作为后续扩展方向。

## 输入格式规划

输入格式按以下优先级支持：

1. `ONNX`：第一阶段实现重点，适合 CNN 模型，也更接近后续 compiler 输入。
2. `safetensors`：后续支持，主要面向 LLM 权重加载与量化扩展。需要注意，`safetensors` 本身只保存张量，完整 LLM 通常还需要模型配置和 tokenizer。
3. `PyTorch`：后续支持，包括 `state_dict` checkpoint、完整 `nn.Module` 或 TorchScript 等形式。

## 输出格式

第一阶段支持两种 ONNX 输出格式：

- `bf16`：输出 bfloat16 ONNX 模型。
- `int8`：输出带 QDQ 节点的 int8 ONNX 模型。

QDQ 指 `QuantizeLinear` / `DequantizeLinear` 节点。int8 量化后模型仍然是 `.onnx` 文件，但图中会显式保存量化和反量化关系，方便 ONNX Runtime 运行和后续 compiler 解析。

计划输出结构：

```text
outputs/resnet18-bf16/
  model.bf16.onnx
  report.json

outputs/resnet18-int8/
  model.qdq.int8.onnx
  report.json
```

其中：

- `model.bf16.onnx`：bf16 ONNX 模型。
- `model.qdq.int8.onnx`：带 QDQ 节点的 int8 ONNX 模型。
- `report.json`：记录量化配置、输入输出信息、参数 dtype、模型大小和验证结果等。

后续如果 wGCompiler 需要额外 metadata，可以再导出独立的 quantization metadata，例如 scale、zero point、axis、量化方式等。

## 量化能力

第一阶段计划支持两种输出类型：

- `bf16`：将较高位宽浮点表示转换为 bfloat16，并输出 bf16 ONNX。
- `int8`：对权重和激活值进行 int8 量化，并输出 QDQ ONNX。

`bf16` 更接近 dtype conversion；`int8` 是第一阶段真正需要重点验证的量化能力。二者是 wGQuant 第一阶段支持的两种输出类型。

第一阶段 int8 量化范围：

- 量化权重。
- 量化激活值。
- per-tensor 或 per-channel 量化。
- 如何保存 scale 和 zero point。

## 校准数据

校准数据是 int8 PTQ 流程中的关键能力。

由于第一阶段需要量化激活值，工具需要支持用户提供校准数据，用于统计 activation 的范围或分布，并生成对应的 scale 和 zero point。

后续可以再支持不依赖校准数据的 weight-only 模式，但它不是第一阶段主路径。

## 验证方式

第一阶段的基本验证目标：

1. 能够读取 ONNX 模型。
2. 能够输出 `bf16` ONNX 模型。
3. 能够输出带 QDQ 节点的 `int8` ONNX 模型。
4. 能够保存量化结果。
5. 能够使用 ONNX Runtime 跑通一次推理。
6. 能够生成基本报告，例如输入格式、输出格式、参数 dtype、模型大小、量化配置等。

后续接入 wGCompiler 后，再增加 compiler 侧的解析和执行验证。

## 暂不包含

第一阶段暂不包含：

- 自定义高性能 kernel。
- 自定义推理 runtime。
- 完整 benchmark 系统。
- 模型训练或微调流程。
- LLM 量化实现。
- GPTQ、AWQ、GGUF 等 LLM 量化和格式支持。

## 可能的使用方式

后续工具可能会提供类似下面的命令行接口。

导出 bf16 模型：

```bash
wgquant export \
  --model ./models/resnet18.onnx \
  --format bf16 \
  --output ./outputs/resnet18-bf16
```

导出 int8 QDQ 模型：

```bash
wgquant quantize \
  --model ./models/resnet18.onnx \
  --format int8 \
  --calibration-data ./data/calibration \
  --output ./outputs/resnet18-int8
```

int8 流程表示：

```text
resnet18.onnx
  -> int8 权重和激活值量化
  -> model.qdq.int8.onnx
```

具体接口将在实现阶段继续调整。

## 后续扩展方向

- 支持 `safetensors` 和 LLM 权重加载。
- 支持 PyTorch checkpoint / TorchScript。
- 支持更多量化方式：per-channel、activation quantization、QAT、mixed precision 等。
- 支持更多输出格式：ONNX、wGCompiler IR、自定义 metadata 等。
- 支持量化前后精度、模型大小和推理延迟对比。
- 接入 wGCompiler，成为 compiler pipeline 的量化模块。

## 当前状态

wGQuant 目前处于早期设计阶段。

当前最重要的待决策问题：

- int8 量化应该优先采用 per-tensor 还是 per-channel 策略。
- QDQ 节点和 scale / zero point metadata 应该如何组织，才能同时便于 ONNX Runtime 验证和后续 wGCompiler 解析。
