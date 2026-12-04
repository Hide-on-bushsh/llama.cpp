# llama.cpp vs sglang：图外开销分析

口径：**排除 kernel 实现差异**，只看框架层结构，重点是图外开销。

环境：鲲鹏 920F，单 NUMA node，Qwen3-0.6B。llama.cpp 用 Q8_0 + `-t 32 -tb 38 -fa off`，sglang 用 GPTQ-Int8 默认配置。负载 750 token 输入、2 token 输出。llama.cpp 的 TTFT 数据为并发 1；sglang 的图外数据取自 bs=1 文本直连，图内数据取自 bs=2 的 trace（两次 prefill 串行、decode 合批）。

---

## 1. 结论速览

| 指标 | llama.cpp | sglang |
|---|---|---|
| 图外开销 | **28 ms** | **约 55 ms** |
| 图内 prefill | 1486 ms | 77 ms（trace 实测） |
| 750 token 总 TTFT | 1515 ms | 132 ms（bs=1） |
| 图外占比 | 1.9% | 42% |

三句话：

1. 两边图外都是几十毫秒：llama.cpp 占 1.9%，可以忽略；sglang 已占 42%，不可忽略。
2. 图外 llama.cpp 更省，约少 26 ms。sglang 的 55 ms 里分词实测约 11.5 ms，其余约 43 ms 在框架路径上；这部分是 IPC 所在，但没有再细分。
3. 图外是 TTFT 的**地板**：kernel 优化到极致后，llama.cpp 最快 28 ms，sglang 最快 55 ms。这个差距无法用 kernel 弥补。

---

## 2. 边界：什么算图外

图内指后端调度器实际执行计算图的时间，其余全部算图外：

| 属于图外 | 属于图内 |
|---|---|
| HTTP 收发、JSON 解析 | 矩阵乘、attention |
| 分词 | rope、rmsnorm、silu |
| 请求排队、slot 选择 | 激活量化 |
| 建图、缓冲分配 | KV cache 读写 |
| 首 token 采样 | 算子间同步 |
| 反分词、流式回包 | |

注意首 token 采样在图外，但它依赖图内算出的 logits，所以图外时间的下界不是 0。

---

## 3. 图外的组成结构

| 环节 | llama.cpp | sglang |
|---|---|---|
| HTTP + JSON | 有 | 有 |
| 分词 | 有，HTTP 线程 | 有，独立进程 |
| 跨进程传递 | **无** | 有，两次（进 Scheduler、出 Detokenizer） |
| 排队 | 主循环轮询 slot | 双队列调度 |
| 前缀匹配 | 无 | radix 查找 |
| 建图 / 缓冲分配 | 每次，同形状命中时跳过 | 图捕获后复用 |
| 首 token 采样 | 与 decode 同线程 | Scheduler 进程内 |
| 反分词 + 回包 | 同进程 | 独立进程 |

一句话概括：**llama.cpp 省掉 IPC，sglang 省掉建图**。这只是结构差异，26 ms 的差具体落在哪一环，见本节末尾的组成对比。

### llama.cpp：每一环都有实测

四个长度逐点测量（同请求配对）：

| L | TTFT | prompt_ms | 图外 |
|---|---|---|---|
| 256 | 382.9 ms | 367.9 ms | 16.5 ms |
| 512 | 990.3 ms | 966.6 ms | 23.5 ms |
| 750 | 1512.4 ms | 1484.8 ms | 28.9 ms |
| 1024 | 2329.8 ms | 2298.5 ms | 31.5 ms |

拟合：

```
图外 = 约 12 ms 固定 + 0.02 ms/token
```

图外**不是常数**，每 token 的边际成本递减：256->512 是 0.027 ms/token，512->750 是 0.023，750->1024 是 0.010。四点最小二乘的截距约 12 ms。

控制实验与验证测量的结果：

| 实验 | 结果 | 结论 |
|---|---|---|
| 采样链缩短到只剩 greedy | +0.6 ms | 采样不是来源 |
| 空闲 5 s 后再请求 | -0.1 ms | 无冷启动 / 唤醒成本 |
| 每请求新建 TCP 连接 | -0.6 ms | 建连不是来源 |
| 只打 `/tokenize` | 6.0 ms 往返 | 分词约 5 ms（750 token） |
| 完全命中 slot 缓存（1 token） | 图外 8.1 ms | 与纯框架约 8 ms 吻合 |

所以：约 8 ms 是纯框架（HTTP、建图、调度、采样、回包）；分词约 5 ms（`/tokenize` 往返 6.0 ms，含 HTTP）；剩余约 16 ms 是 `prompt_ms` 之外的逐 token 准备，最可能是 KV 序列与 batch 的工作。这部分只占总 TTFT 的 1.1%，不值得继续追。

### sglang：图内可测，图外靠差减

sglang 的 trace（`sglang_graph_pp0_dp0_tp0.jsonl`）能直接读出图内时间，三次重复结果稳定：

| 前向 | 图内耗时（3 次重复） |
|---|---|
| EXTEND 750 token | 76.4-77.3 ms，均值 76.7 |
| decode bs=2 | 15.18-15.31 ms，均值 15.25 |

日志显示两条 `Prefill batch` 都是 `#new-seq: 1`（768 是 padding 后的计数），两次 prefill 没有合批，在同一 DP rank 上串行，间隔 7-8.5 ms，与 trace 一致。bs=2 基准里两个请求的 TTFT 只差 7.6 ms，是发送错峰约 78 ms 抵消了排队，不能用来做图外减法。

图内去向（一次 77.2 ms 的窗口）：matmul 33.6 ms（43.6%）、attention 21.0 ms（27.2%）、qk-norm + rope 9.8 ms（12.7%），其余 norm、silu、量化、KV 写入合计约 12.5 ms。

图外只能靠客户端减：bs=1 文本直连 TTFT 131.9 ms 减图内 76.7 ms，得 **约 55 ms**。decode 同理：客户端 TPOT 19.9 / 25.0 ms 减图内 15.25 ms，每 token 另有约 5-10 ms 图外；decode 图内第二名是 `contiguous_kunpeng` 3.0 ms，仅次于 attention 6.0 ms。

trace 采在 TP worker 进程内、只在 forward 窗口内，HTTP、tokenizer、detokenizer 三个进程不在其中。所以 55 ms 的大头不在前向之间（间隙只有 2.5-8.5 ms），而在首个前向之前和首 token 之后。`/v1/tokenize` 扫描显示 750 token 的分词路径只有约 11.5 ms（6 ms + 0.007 ms/token），剩下约 43 ms 在非分词的框架路径上。

### 组成对比：差距落在框架路径

前面的表说明环节落在哪个进程，这张表说明每一环花了多少：

| 环节 | llama.cpp | sglang | 依据 |
|---|---|---|---|
| 分词路径 | 约 5 ms | 约 11.5 ms | llama.cpp `/tokenize` 往返 6.0 ms；sglang `/v1/tokenize` 扫描：750 token 约 11.3-12.1 ms，拟合 6 ms + 0.007 ms/token |
| HTTP + JSON | 含在 8 ms 固定 | 未单测 | 1 token 缓存命中实测 8.1 ms |
| 建图 / 缓冲 | 含在 8 ms | 稳态约 0 | 图捕获一次性，冷启动 290-330 ms |
| 调度 / 排队 | 含在 8 ms | 未单测 | 前向间隙 2.4-8.5 ms |
| 采样 | 约 0.6 ms | 未单测 | greedy 对照 +0.6 ms |
| 反分词 + 回包 | 含在 8 ms | 未单测 | 独立 Detokenizer 进程 |
| 逐 token 准备 | 约 16 ms | 未单测 | `prompt_ms` 之外的残差 |
| 合计 | 28.9 ms（分词约 5 + 其余约 24） | 约 55 ms（分词约 11.5 + 其余约 43） | |

26 ms 的差里，分词只占约 6 ms，框架路径占约 20 ms。IPC 就在这条框架路径上，但现有数据没有把它从 HTTP、调度、采样、反分词、回包里单独分离出来。要定论，需在 sglang 的 HTTP 入口、tokenizer 出口、scheduler 入口、detokenizer 出口各打一个时间戳。

---

## 4. 图外的三个维度

| 维度 | 是否影响图外 | 证据 |
|---|---|---|
| 输入长度 | **线性相关，但很弱** | 750 token 时与长度相关的约 21 ms（分词 5 + 逐 token 准备 16），只占总 TTFT 的 1.4% |
| 批大小 | **弱相关** | llama.cpp bs=2 时约 1.0-1.3 倍，不是 2 倍；图外主要按请求次数计费 |
| 并发 | llama.cpp 基本无关；sglang 有排队图外 | llama.cpp bs=2 合批，TTFT 从 1515 涨到 3108 ms，增量全在图内，图外仍约 29 ms；sglang 两次 prefill 串行，第二个多等约 86 ms（77 + 8.5），属于排队，计入图外 |

容量规划时应按 `约 12 ms + 0.02 ms * 输入 token 数` 估算，而不是一个固定常数。

---

## 5. 一个结构性差异：短输入时 llama.cpp 更快

```
llama.cpp: 约 12 + 1.4~2.0 * L   (截距取图外拟合的 12 ms；图内每 token 从 256 点的 1.4 升到 750 点的 2.0)
sglang   : 55 + 0.12 * L         (图内 0.103 + 图外 0.02)
```

交点约 **30 token**。

- 1 token：llama.cpp 约 13 ms，sglang 约 55 ms
- 32 token：llama.cpp 约 58 ms，sglang 约 59 ms（接近持平）

原因就是图外结构：llama.cpp 固定成本低，sglang 每 token 成本低一个数量级。输入越短，固定成本占比越高，llama.cpp 越占优。

---

## 6. 冷热行为：两边机制不同

llama.cpp 只有一种路径，首次与后续都在 1515 ms 左右。图复用只跳过建图和缓冲分配（1-3 ms），不改变 kernel，没有冷热跳变。

sglang 按形状计费：

| 长度 | 首次（含图捕获） | 稳态 |
|---|---|---|
| 128 | 375 ms | 89 ms |
| 256 | 405 ms | 117 ms |
| 512 | 437 ms | 110 ms |
| 750 | 433 ms | 132 ms |
| 1024 | 466 ms | 163 ms |

每个新长度桶首次多约 290-330 ms。512 的稳态低于 256，可能是噪声或 padding 桶不同，不影响结论。生产中长度被 padding 归到有限几个桶，预热后都走稳态，所以 55 ms 的图外是稳态值，不含这部分。

---

## 7. 其他结构性差异

| 维度 | llama.cpp | sglang | 影响 |
|---|---|---|---|
| 进程模型 | 单进程 | 三进程 + ZMQ | sglang 多两次跨进程传递，IPC 落在 43 ms 的框架路径里 |
| 前缀缓存 | 单 slot，不跨 slot 共享 | radix 全局共享 | llama.cpp 切 slot 即失效；sglang 可跨请求、跨并发复用 |
| 长 prompt 分词 | 约 5 ms，在 HTTP 线程串行 | 约 11.5 ms，独立进程 | llama.cpp 分词推迟该请求入队；sglang 可与上一批计算重叠 |
| 部署依赖 | 单二进制 | KUPL + KUTACC + HPCKit | 只影响部署与版本对齐，不影响运行时开销 |

---

## 8. 结论

1. **图外 llama.cpp 更省**：28 对 55 ms。差值里分词只占约 6 ms，框架路径占约 20 ms；IPC 在后者中，但未单独测出。
2. **图外是 TTFT 的地板**：kernel 到极致时 llama.cpp 下限 28 ms，sglang 55 ms，llama.cpp 反而占优。sglang 图外占比已 42%，图内优化越多，这个差距越关键。
3. **图外与输入长度弱相关**（约 0.02 ms/token），与批大小弱相关，主要按请求次数计成本；交叉点在 30 token 附近。
4. **归因状态**：llama.cpp 已拆到 `12 ms 固定 + 0.02 ms/token`（分词 5、框架 8、逐 token 准备 16）；sglang 拆到分词 11.5、框架路径 43，后者需服务端时间戳再分。
