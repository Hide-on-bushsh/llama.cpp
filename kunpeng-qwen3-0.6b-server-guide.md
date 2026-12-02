# 鲲鹏 Qwen3-0.6B llama.cpp 服务配置说明

适用机器: 2 socket / 16 个可用 NUMA node / 608 逻辑核（无 SMT）。
验证版本: llama.cpp `8e23278c7 (12826)`，模型 Qwen3-0.6B Q8_0 GGUF（596.05 M 参数，604.15 MiB）。

---

## 1. 最重要的一件事

**必须设置 `KMP_AFFINITY=scatter`。**

本机 OpenMP 运行时（bisheng 的 libomp）环境里存在 `KMP_AFFINITY=disabled`。在这个状态下，所有 OMP worker 会被唤醒到主线程所在的同一个 CPU 上：

- 16 线程时 `ps -L -o tid,psr` 显示 PSR 全部为 `1`
- 每线程 CPU 占用 6-7%，合计仅约 1 核
- pp512 只有 16.45 t/s

设置 `KMP_AFFINITY=scatter` 后线程正确分散（PSR 0-15），同样 16 线程 pp512 达到 308.92 t/s，提升 18.7 倍。

这一项与 llama.cpp 版本、量化类型、NUMA 绑定都无关，是本机部署的前提。

---

## 2. 硬件与拓扑

```
node 0-15 : 每 node 38 核，约 32 GB 内存
  node 0  : cpu 0-37
  node 1  : cpu 38-75
  ...
  node 15 : cpu 570-607
node 16-31: 无 CPU，各 4 GB HBM
```

- `Thread(s) per core: 1`，无超线程。
- cgroup `cpuset.cpus` 为 `0-607`，不构成限制。
- 登录 shell 默认 affinity 是 16 个散核（`37,75,113,...,607`，每 node 一个）。这只是默认值，`taskset` 可以覆盖。
- `GGML_MAX_N_THREADS = 512`，单进程最多 512 线程。

---

## 3. 环境变量

```bash
export KMP_AFFINITY=scatter        # 必须
unset OMP_NUM_THREADS              # env.sh 会设成 1，基准测试时必须去掉
```

`OMP_WAIT_POLICY` 实测无显著影响（active 304.54 vs passive 310.50），不建议设置，避免白白占用核。

---

## 4. 服务启动（推荐：单 node 一副本）

```bash
export KMP_AFFINITY=scatter

env -u OMP_NUM_THREADS \
  numactl --membind=0 taskset -c 0-37 \
  ./build/bin/llama-server \
  -m /root/pacific_ext/huawei/x30060150/weights/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf \
  -a qwen3 \
  -t 32 -tb 38 -np 8 -c 32768 -b 2048 -ub 512 \
  -lm none -fa off \
  --host 0.0.0.0 --port 8000 --metrics --jinja
```

要点：

- `-lm none`：模型在 NFS 上，必须禁用 mmap，否则每次读权重都走网络。
- `-t 32`：生成用 32 线程（decode 最优）。
- `-tb 38`：prefill 用 38 线程。实测 pp750 从 355.87（32 线程）提升到 427.29（38 线程），`-ub 512` 下为 506.64。
- `-ub 512`：保持默认。实测 750 token 时 `-ub 1024` 会让 pp 从 506.64 降到 430.70。
- `-np 8 -c 32768`：8 个 slot，每 slot 4096 上下文。
- `-fa off`：prefill 优先。若要长输出优先，改 `-fa on`（见第 6 节）。

多副本部署时，副本 i 用 `taskset -c $((i*38))-$((i*38+37))` 与 `--membind=$i`，每 node 一个副本。

---

## 5. 基准数据（Q8_0，单 node，`-fa off`）

### prefill pp512

| 线程数 | 1 | 4 | 8 | 16 | 24 | 32 | 38 |
|---|---|---|---|---|---|---|---|
| t/s | 34.07 | 121.67 | 207.73 | 308.92 | 419.79 | 468.03 | 526.40 |

### prefill pp750（750 token 输入）

| 配置 | pp750 |
|---|---|
| 32 线程, `-ub 1024` | 355.87 |
| 38 线程, `-ub 1024` | 427.29 |
| 38 线程, `-ub 512` | **506.64** |

注意 `-ub 1024` 在这个长度上反而更慢，保持默认 `-ub 512`。

### decode tg32

| 线程数 | 1 | 8 | 16 | 32 |
|---|---|---|---|---|
| `-fa off` | 15.46 | 39.99 | 51.61 | 68.14 |
| `-fa on` | 24.32 | 47.64 | 59.64 | 81.12 |

### 跨 node 扩展（prefill，`-t` 等于核数，`--interleave`）

| 配置 | pp512 |
|---|---|
| 1 node / 38 线程 | 537.49 |
| 2 node / 76 线程 | **755.59** |
| 4 node / 152 线程 | 680.60 |
| 8 node / 304 线程 | 625.02 |

单实例在 2 个 node 达到峰值，继续加 node 因同步和远端访问反而变慢。

### KleidiAI 无收益

| | plain `build` | `build-kleidiai` |
|---|---|---|
| pp512 t=32 | 434.10 | 467.86 |
| pp512 t=38 | 537.49 | 524.93 |
| tg32 t=32 | 76.57 | 80.40 |

差异在测量波动范围内，且 KleidiAI 版额外占用约 1.1 GB repack 缓冲。**部署使用 `./build/bin/llama-server`。**

---

## 6. Flash Attention 取舍

| | prefill pp512（t=32） | decode tg32（t=32） |
|---|---|---|
| `-fa off` | 468.03 | 68.14 |
| `-fa on` | 348.62 | 81.12 |

`-fa off` 让 prefill 快 34%，`-fa on` 让 decode 快 19%。按业务选择：

- 短输入短输出（<50 token）：`-fa off`
- 长输出为主：`-fa on`

---

## 7. 实测服务指标（4 并发，input 512 / output 16）

| 配置 | TTFT | TPOT | 端到端 |
|---|---|---|---|
| 单 node `-t 32 -tb 32` | 1256 ms | 19.08 ms | 1.54 s |
| 双 node `-t 32 -tb 76` | 830 ms | 28.66 ms | 1.26 s |
| sglang 单副本（参考） | 110 ms | 15.87 ms | 0.35 s |

双 node 的 TTFT 更好但 TPOT 差 50%（decode 线程跨 node、权重 interleave）。按输出长度选择：

| 输出 token | 单 node | 双 node |
|---|---|---|
| 16 | 1.54 s | 1.26 s |
| 128 | 3.70 s | 4.50 s |
| 256 | 6.14 s | 8.17 s |

**输出超过约 50 token 时用单 node。**

---

## 8. 压测接口

llama.cpp 没有 `/generate`（那是 sglang 的）。对应接口：

| 用途 | 路径 |
|---|---|
| 原生补全 | `POST /completion` |
| OpenAI 补全 | `POST /v1/completions` |
| OpenAI 对话 | `POST /v1/chat/completions` |

`sglang` 的压测脚本改两处即可复用：

- URL 改为 `/v1/completions`
- 请求体用 `{"prompt": ..., "max_tokens": 16, "stream": true}`
- 流式增量在 `choices[0].delta.content`

TTFT 必须用 `stream: true` 测量。

---

## 9. 排查清单

任何基准或服务启动前，先确认线程真的分散了：

```bash
# 1. 当前 shell 允许的 CPU
grep Cpus_allowed_list /proc/self/status

# 2. taskset 子进程实际得到的范围
numactl --membind=0 taskset -c 0-37 bash -c 'grep Cpus_allowed_list /proc/self/status'

# 3. 运行中每个线程所在 CPU（应分散，不应全相同）
ps -L -o tid,psr,pcpu -p $(pgrep -f llama-bench | head -1)
```

第 3 条如果 PSR 全相同，说明 `KMP_AFFINITY` 没生效。

---

## 10. 已知限制与后续方向

- **prefill 仍是短板**：单核约 18 GFLOP/s，参考实现（sglang + kutacc int8/SME）约 174 GFLOP/s，差约 10 倍。所有线程、NUMA、FA 因素已排除，剩余差距来自 kernel。
- **Q4_0 / Q4_K_M 已决定不做**：4-bit 对 0.6B 小模型的精度影响不可控，收益不足以抵消质量风险。当前 Q8_0 配置即为最终版本。
- **进一步提速只能替换 GEMM**：接入 kutacc 的 per-row int8 + SME bf16 GEMM。KleidiAI 的 Q4_0 SME 内核需要 SME2，本机只有 SME，用不上。
