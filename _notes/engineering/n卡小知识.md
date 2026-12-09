这篇笔记整理两个在 NVIDIA GPU / Jetson 机器人视觉流水线里非常常用的加速机制：**CUDA Graph** 和 **NITROS**，以及它们配合使用时最容易踩的坑和工程解法。

## 一、CUDA Graph 是什么？

**CUDA Graph（CUDA 图）**是 NVIDIA 从 CUDA 10 开始引入的一种 GPU 任务调度机制。它把一连串原本需要 CPU 逐个下发的 GPU 操作（Kernel 启动、内存拷贝等），提前打包成一张**有向无环图（DAG）**；之后 CPU 只需发一次指令，就能让 GPU 按图一次性跑完所有操作。

### 为什么需要 CUDA Graph？（解决什么痛点）

在传统的 CUDA Stream 编程模式下，每执行一个算子（Kernel），CPU 都要通过驱动层向 GPU 发起一次 Launch（启动请求）。每次 Launch 都有固定的 CPU 端调度开销（通常在几微秒到十几微秒）：

- 如果单个 Kernel 很大（比如大矩阵乘法，GPU 跑好几毫秒），这点 CPU 开销可以忽略。
- 如果程序里充斥着大量 **小 Kernel**（每个在 GPU 上只跑几微秒），就会出现 **CPU-bound**（CPU 发射速度跟不上 GPU 执行速度）：GPU 跑完一个算子后只能干等 CPU 发下一个，Timeline 上会出现大量空白间隙（**Bubble**），GPU 利用率上不去。

![图 1：传统 CUDA Stream 与 CUDA Graph 执行时间轴对比](/assets/images/engineering/cuda-graph-timeline.svg)

**CUDA Graph 的解法**是把“定义任务”和“执行任务”拆开：既然每次迭代要跑的算子序列都一样，不如提前把整套流程录制成一张图并做好准备工作；真正运行时，CPU 只需要做一次提交，把所有调度开销压缩到极低，消除了算子之间的空隙。

> **省流版：** CUDA Graph 可以把下发给 GPU 的操作打包成一张有向图，相关函数和依赖都能包含在图里，整个流程做成一个大的标准化执行层。节省的就是 CPU 指令下发和等待指令完成的空转时间，在高频启动小 Kernel、大模型推理时特别有用。

### 使用坑点

> **注意：** CUDA Graph 本质上是用**灵活性**换**低延迟**，它要求执行过程高度“静态”：
>
> - **显存地址固定**：图里记录的是捕获那一刻各输入/输出张量的显存指针。下次重放传入新数据时，不能直接传新 Tensor，而必须把新数据原地拷贝（in-place copy）到捕获时占好的静态缓冲区里。
> - **不支持 CPU-GPU 同步与动态控制流**：捕获期间不能有依赖 GPU 结果的 CPU 端 `if/else`（例如 PyTorch 里的 `.item()`、动态长度循环），也不能在图内部做全设备同步。
> - **动态 Shape 适配成本高**：如果输入尺寸（如 `batch size`、序列长度）频繁变化，同一张图无法直接复用。工程上的常见做法是**分桶（Bucketing）**——预先为几个固定尺寸（如 `batch = 1, 2, 4, 8, 16`）分别捕获多张图，运行时向上对齐并做 padding。

---

## 二、NITROS 是什么？

**NITROS** 全称 **NVIDIA Isaac Transport for ROS**，是 NVIDIA 为 ROS 2 推出的一套硬件加速数据传输框架。

### 为什么需要 NITROS？

假设你有一条典型的机器人视觉流水线：

> **相机采集 → 去畸变 → 缩放/裁剪 → TensorRT 推理 → 后处理**

在原生 ROS 2 中，即使每个节点内部都用 CUDA 做了加速，节点之间通过 Topic 传标准消息（如 `sensor_msgs/Image`）时，数据流依然是割裂的：

> **GPU 算完 → 拷回 CPU 内存 → 封装成 ROS 2 消息发出去 → 下游节点收到 → 再拷回 GPU 显存**

每过一个节点就要来回“搬砖”一次。对于多路高分辨率、高帧率相机（尤其是 Jetson 这类内存带宽和 CPU 算力都很宝贵的边缘设备），大量时间和算力全浪费在内存拷贝和格式转换上。

![图 2：原生 ROS 2 与 NITROS 零拷贝数据流对比](/assets/images/engineering/nitros-zero-copy.svg)

### 核心工作原理

NITROS 依托 ROS 2（Humble 及以上）的 **Type Adaptation（类型适配，REP-2007）** 和 **Type Negotiation（类型协商）** 机制，做了两件关键的事：

- **类型适配（Type Adaptation）**：节点内部不再使用 CPU 上的标准 ROS 2 消息结构，而是直接使用指向 GPU 显存（或 Jetson 硬件加速器内存）的封装类型（如 `NitrosImage`、`NitrosTensorList`）。
- **类型协商（Type Negotiation）**：上下游节点建立连接时，会自动“商量”双方都能接受的最佳内存格式和布局：
  - **两边都是 NITROS 节点**：协商成功后，直接通过指针传递显存句柄，数据全程留在 GPU / VIC / DLA 等硬件引擎里，实现 **Zero-Copy（零拷贝）**。
  - **一边是普通 ROS 2 节点**：自动回退（**Fallback**）为标准 ROS 2 消息，由 NITROS 负责自动转换。这样你依然可以用 `rviz2`、`ros2 bag` 或任何开源 ROS 2 节点无缝对接，不需要重写整个系统。

底层实现上，NITROS 节点实际上把 NVIDIA 的图执行引擎 **GXF（Graph Execution Framework）** 封装成了标准 ROS 2 节点的样子。

### 使用坑点

> **注意：**
> 1. **必须同进程运行**：上下游节点必须在同一个进程里，也就是必须以组件（Component）的形式加载到同一个 `component_container` 进程中；一旦跨进程或跨机通信，就会退化回常规拷贝并执行序列化。
> 2. **硬件绑定**：必须依赖 NVIDIA GPU / Jetson 平台。

---

## 三、CUDA Graph 与 NITROS 如何配合？

**CUDA Graph 和 NITROS 是分层互补的关系：**

- **外层（节点之间）用 NITROS**：把多个 ROS 2 节点放进同一个 `component_container` 进程，通过显存指针传递实现节点间零拷贝。
- **内层（单个节点内部）用 CUDA Graph**：在算子多、易受 CPU 调度瓶颈影响的节点内部（如 TensorRT 推理、特征提取、自定义后处理），把整串 CUDA 算子打包成图，实现单次发射、低延迟执行。

![图 3：NITROS 与 CUDA Graph 分层协作架构及显存地址冲突](/assets/images/engineering/nitros-cuda-graph-arch.svg)

### 结合时最核心的坑：动态显存池 vs 静态地址

把两者真正结合起来时，一定会遇到一个底层冲突：

- **NITROS 是“动态地址”**：NITROS（底层 GXF）使用显存池（Memory Pool）管理数据，每来一帧新图像，传进来的显存指针可能是轮换的（比如第 1 帧是 `ptr_A`，第 2 帧是 `ptr_B`，第 3 帧是 `ptr_C`）。
- **CUDA Graph 是“静态地址”**：CUDA Graph 捕获时，把输入/输出的显存地址写死在图里了。如果下一帧 NITROS 传了新地址，直接 `cudaGraphLaunch` 读的还是旧地址。

工程上有 **3 种标准解法**：

| 方案 | 核心做法 | 是否零拷贝 | 实现复杂度 | 适用场景 |
| --- | --- | --- | --- | --- |
| **方案 A：静态缓冲区 + GPU 内拷贝** | 预分配 `static_input_buf`，收到 NITROS 指针后同 Stream 内 `cudaMemcpyAsync`（D2D）拷入再重放 | 否（仅 GPU 内部拷贝） | 最低 | 最稳妥、首选快速落地 |
| **方案 B：按地址缓存多张 Graph** | 用 `(input_ptr, output_ptr)` 作 Key 建哈希表缓存 `cudaGraphExec_t`，命中直接重放 | 是 | 中等 | 内存池槽位数量有限且固定（如 4~8 块） |
| **方案 C：动态更新图节点参数** | 每次重放前用 `cudaGraphExecKernelNodeSetParams` / `cudaGraphExecUpdate` 替换首尾指针 | 是 | 较高 | 自己手写 CUDA 算子、需只维护一张图 |

具体实现要点如下：

- **方案 A（静态缓冲区 + GPU 内部拷贝）**：在节点内部预先分配一块地址固定的 `static_input_buf`，CUDA Graph 绑定在这块静态显存上。每次收到 NITROS 指针后，在同一个 CUDA Stream 里做一次 Device-to-Device（D2D）的 `cudaMemcpyAsync` 拷进 `static_input_buf`，紧接着 `cudaGraphLaunch`。虽然多了一次显存内部拷贝，但完全在 GPU 高带宽显存里异步完成、不经过 CPU 和 PCIe，开销通常远小于原来的 CPU↔GPU 拷贝，实现也最简单。
- **方案 B（按地址缓存多张 Graph）**：NITROS 内存池的槽位数量通常是有限且固定的（比如循环使用 4~8 块显存）。可以用 `(input_ptr, output_ptr)` 作为 Key 建一个哈希表缓存 `cudaGraphExec_t`：第一次遇到某个指针组合时捕获一张图并缓存，之后再遇到同一块显存直接命中缓存 `cudaGraphLaunch`。真正零拷贝且零参数更新开销，缺点是会多占一点显存/图对象开销（槽位多时组合数可能变大）。
- **方案 C（动态更新图节点参数）**：每次 `cudaGraphLaunch` 前，调用 CUDA API（如 `cudaGraphExecKernelNodeSetParams` 或 `cudaGraphExecUpdate`）只把图里首尾节点的输入/输出显存指针改成当前帧的 NITROS 指针，再发射执行。同样做到零拷贝且只需维护一张图，但需要精确管理图里哪些 Kernel 用到了外部指针，适合自己手写 CUDA 算子的场景。

### 另一个必踩的注意点：异步流同步

> **避坑提醒：** 上游 NITROS 节点把图像写入显存、下游节点启动 CUDA Graph，两者都是异步的：
>
> - **千万不要**在回调里用 `cudaDeviceSynchronize()` 死等上游写完，否则 CPU 会被阻塞，流水线并行度直接崩掉。
> - **正确做法**是让上下游共享同一个 CUDA Stream，或者用 `cudaEventRecord` + `cudaStreamWaitEvent` 在 GPU 端建立依赖，保证上游写完后再跑下游的 CUDA Graph，全程不打断 CPU。
