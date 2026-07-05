# wGQuant 初版项目设计方案

## 1. 项目定位

wGQuant 是一个个人开源模型量化工具，第一阶段聚焦 CNN 模型的 ONNX 量化流程。

项目先作为独立工具开发，用于验证量化流程、格式转换、QDQ ONNX 导出和 ONNX Runtime 推理正确性。功能稳定后，核心能力将逐步接入 wGCompiler，作为 compiler pipeline 中的量化模块。

## 2. 第一阶段目标

第一阶段目标是实现一个可运行、可验证、边界清晰的 ONNX CNN 量化工具。

核心能力：

- 读取 ONNX 模型。
- 导出 bf16 QDQ ONNX 模型。
- 导出 int8 QDQ ONNX 模型。
- 对权重和激活值进行量化，目标类型支持 `bf16` 和 `int8`。
- 支持 calibration 数据，用于统计激活值范围并生成量化参数。
- 使用 ONNX Runtime 验证量化后模型可以运行。
- 生成量化报告。

第一阶段不实现：

- 自定义高性能 kernel。
- 自定义推理 runtime。
- 训练或微调流程。
- LLM 量化。
- GPTQ、AWQ、GGUF 等 LLM 相关能力。

## 3. 输入与输出

### 输入格式

第一阶段只支持：

```text
ONNX (.onnx)
```

后续扩展顺序：

```text
ONNX
  -> safetensors
  -> PyTorch checkpoint / TorchScript
```

### 输出格式

第一阶段支持两类带 QDQ 表达的 ONNX 输出：

```text
bf16 QDQ ONNX:
  model.qdq.bf16.onnx
  report.json

int8 QDQ ONNX:
  model.qdq.int8.onnx
  report.json
```

两种输出都使用 QDQ 表达：

```text
QuantizeLinear
DequantizeLinear
```

QDQ 节点用于在 ONNX 图中显式表达量化或精度转换关系，方便 ONNX Runtime 运行，也方便后续 wGCompiler 解析。

## 4. 统一量化流程

wGQuant 第一阶段采用统一量化流程，`bf16` 和 `int8` 的行为保持一致，区别只在目标类型和对应的量化参数表达。

```text
输入 ONNX
  -> 加载模型
  -> 图预处理
  -> 识别可量化算子
  -> 收集权重 tensor
  -> calibration 统计 activation 范围
  -> 根据目标类型计算量化参数
  -> 插入 QDQ 节点
  -> 保存 QDQ ONNX
  -> 生成 report.json
  -> ONNX Runtime 验证
```

目标类型：

- `bf16`：输出 `model.qdq.bf16.onnx`。
- `int8`：输出 `model.qdq.int8.onnx`。

其中，`bf16` 和 `int8` 都通过 QDQ ONNX 表达量化边界。后续 wGCompiler 可以使用同一套 QDQ 解析逻辑处理两种输出。

第一阶段重点支持的算子：

- `Conv`
- `Gemm`
- `MatMul`
- `BatchNormalization`
- `Relu`
- Pooling 类算子

其中，真正优先量化的是计算密集型算子附近的权重和激活：

- `Conv`
- `Gemm`
- `MatMul`

不同目标类型的差异只体现在：

- 目标 dtype。
- 量化参数的计算方式。
- QDQ 节点所引用的 scale / zero point / dtype 表达。
- ONNX Runtime 或 wGCompiler 后续 lowering 方式。

## 5. Calibration 设计

激活值在推理时由算子产生，量化工具不能提前保存所有激活值。

Calibration 的作用是用代表性输入样本运行浮点模型，统计每个 activation tensor 的范围或分布，然后为目标类型计算量化参数。

常见量化参数包括：

```text
scale
zero_point
axis
target dtype
```

第一阶段 calibration 先支持最小可用流程：

- 用户提供 calibration 数据目录。
- 工具构造输入 batch。
- 使用 ONNX Runtime 跑浮点 ONNX。
- 记录目标 activation tensor 的 min / max。
- 根据目标类型计算量化参数。

后续可以扩展更多 observer：

- MinMax
- MovingAverageMinMax
- Histogram
- KL
- MSE

## 6. QDQ 插入策略

QDQ 不是每个算子后面都机械插入，而是围绕需要量化的 tensor 和目标算子插入。

第一阶段策略：

- 对 `Conv` / `Gemm` / `MatMul` 权重插入 weight QDQ。
- 对目标算子的输入 activation 插入 activation QDQ。
- 对目标算子的输出 activation 插入 activation QDQ。
- 量化参数作为 ONNX initializer 保存。

典型模式：

```text
activation
  -> QuantizeLinear
  -> DequantizeLinear
  -> Conv / Gemm / MatMul
  -> QuantizeLinear
  -> DequantizeLinear
```

ONNX Runtime 或后续 compiler 可以识别 QDQ pattern，并在图优化或 lowering 阶段映射为目标 dtype 的算子。

`bf16` 和 `int8` 使用相同的插入策略：

```text
target dtype = bf16
  -> 插入 bf16 QDQ
  -> 保存 model.qdq.bf16.onnx

target dtype = int8
  -> 插入 int8 QDQ
  -> 保存 model.qdq.int8.onnx
```

## 7. 模块划分

初版可以按以下模块拆分：

```text
wgquant/
  cli/
    main.py
  onnx/
    loader.py
    saver.py
    inspector.py
    qdq.py
  quantization/
    observer.py
    calibrator.py
    params.py
    weight.py
  verify/
    ort.py
  report/
    report.py
```

模块职责：

- `cli`：命令行入口。
- `onnx.loader` / `onnx.saver`：ONNX 模型加载和保存。
- `onnx.inspector`：检查模型算子、输入输出和可量化节点。
- `onnx.qdq`：插入 QDQ 节点。
- `quantization.observer`：统计 tensor 范围。
- `quantization.calibrator`：执行 calibration。
- `quantization.params`：根据目标 dtype 计算量化参数。
- `quantization.weight`：处理权重量化。
- `verify.ort`：ONNX Runtime 推理验证。
- `report`：生成量化报告。

## 8. CLI 设计草案

导出 bf16 QDQ：

```bash
wgquant export \
  --model ./models/resnet18.onnx \
  --format bf16 \
  --output ./outputs/resnet18-bf16
```

导出 int8 QDQ：

```bash
wgquant quantize \
  --model ./models/resnet18.onnx \
  --format int8 \
  --calibration-data ./data/calibration \
  --output ./outputs/resnet18-int8
```

后续可增加配置文件：

```bash
wgquant quantize --config ./configs/resnet18-int8.yaml
```

## 9. 报告内容

`report.json` 初版可以包含：

- 输入模型路径。
- 输出模型路径。
- 输出格式：`bf16_qdq` 或 `int8_qdq`。
- opset 版本。
- 输入输出 tensor 信息。
- 可量化算子数量。
- 已量化算子数量。
- 权重 dtype 统计。
- scale / zero point 数量统计。
- calibration 样本数量。
- ONNX Runtime 验证结果。
- 原模型大小和量化后模型大小。

## 10. 参考项目

第一阶段重点参考三个项目：

1. ONNX Runtime Quantization
   - 参考 QDQ ONNX 导出、static quantization、CalibrationDataReader、scale / zero point 表达。

2. Qualcomm AIMET
   - 参考 CNN PTQ 原理、Observer、Calibration、BatchNorm Folding、Cross-Layer Equalization。

3. AMD Quark
   - 参考 ONNX 量化流程、Vitis AI / compiler 生态衔接、面向后端的量化工具设计。

## 11. 里程碑

### M0：项目骨架

- 创建 Python 包结构。
- 创建 CLI 入口。
- 添加基础配置和依赖。

### M1：ONNX 读取与检查

- 加载 ONNX 模型。
- 打印输入输出信息。
- 统计算子类型。
- 识别可量化算子。

### M2：bf16 QDQ 导出

- 复用统一量化流程。
- 目标 dtype 设置为 bf16。
- 计算 bf16 量化参数。
- 插入 bf16 QDQ。
- 保存 `model.qdq.bf16.onnx`。
- 使用 ONNX Runtime 验证。
- 生成报告。

### M3：Calibration

- 支持 calibration 数据输入。
- 使用 ONNX Runtime 跑浮点模型。
- 统计 activation min / max。
- 生成 activation 量化参数。

### M4：int8 QDQ 导出

- 复用统一量化流程。
- 目标 dtype 设置为 int8。
- 计算权重和激活的 int8 量化参数。
- 插入 int8 QDQ。
- 保存 `model.qdq.int8.onnx`。
- 使用 ONNX Runtime 验证。
- 生成报告。

### M5：wGCompiler 对接准备

- 梳理 QDQ ONNX 到 wGCompiler IR 的映射关系。
- 明确 scale / zero point / axis / dtype / layout 的读取方式。
- 评估是否需要独立 metadata 导出。

## 12. 待决策问题

- bf16 和 int8 的 QDQ 参数表达如何统一抽象。
- int8 量化优先采用 per-tensor 还是 per-channel。
- activation observer 第一版使用 MinMax 还是 Histogram。
- QDQ 插入策略是否完全对齐 ONNX Runtime，还是保留 wGCompiler 友好的自定义约束。
- bf16 QDQ ONNX 和 int8 QDQ ONNX 的 runtime 验证是否需要分别适配。
- report 是否使用 JSON 即可，还是同时输出 Markdown。
