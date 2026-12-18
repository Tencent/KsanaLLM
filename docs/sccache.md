# 编译加速：sccache + Triton 产物缓存

编译被拆成三段省时间：C/C++ 和 CUDA 走 sccache，Triton/TileLang 的 kernel 生成走产物缓存，
第三方依赖放在 build 目录外面复用。开关都收敛在 `tools/sccache_env.sh`。

效果（同机实测，`-DSM=90a`，不含 Test）：冷机 23 分半 → 热机 **5 分钟**
（Ninja 305s / Makefiles 328s）。带 Test 的全量 73 分钟 → 6 分半。
热编译里 86.9s 是 4.2 G 的链接，省不掉，详见第三节。

## 一、快速开始

```bash
export SCCACHE_REDIS_ENDPOINT=redis://<host>:<port>
export SCCACHE_REDIS_PASSWORD='<password>'

tools/sccache_env.sh init
```

`init` 做三件事：装好 sccache、写好配置、拉起 server 并确认它读到了配置。可以重复执行，
配置内容没变就不动文件、不重启 server。

之后按平时方式编译即可，不需要再 `source` 任何东西。**推荐用 Ninja**（同机实测比
Makefiles 快约 7%，见第三节）：

```bash
mkdir build && cd build
cmake -G Ninja -DSM=90a -DCMAKE_BUILD_TYPE=Release .. && ninja -j96
```

Makefiles 也能用，不写 `-G` 就是这个（cmake 的默认）：

```bash
cmake -DSM=90a -DCMAKE_BUILD_TYPE=Release .. && make -j96
```

> **生成器与依赖目录：已自动隔离，不用手动处理。**
> 依赖目录下每个子构建（boost / flashinfer / fmt / yaml-cpp / opentelemetry …）都把
> 生成器记在自己的 `CMakeCache.txt` 里，混用会报
> `generator : Ninja does not match the generator used previously: Unix Makefiles`。
> 所以默认依赖目录按生成器分开：
>
> | 生成器 | 默认依赖目录 |
> |---|---|
> | Makefiles（不写 `-G`） | `$KSANA_CACHE_ROOT/deps` |
> | Ninja | `$KSANA_CACHE_ROOT/deps-ninja` |
>
> 两者各有一套依赖，可以并存，互不影响。Makefiles 沿用不带后缀的路径，已有缓存不会失效。
>
> 代价是**每套依赖首次要各建一次**（实测 configure 84s → 424s），而且两套目录的 `-I`
> 路径不同，C/C++ 缓存也分成两个体系（见第三节）。所以同一个人别来回切换生成器：
> 选一个用下去。
>
> 想强制共用一份（例如全团队统一用 Ninja），显式指定即可：
> `export KSANA_DEPS_DIR=/path/deps`。

也可以用脚本包一层：

```bash
tools/sccache_env.sh build              # 自动 configure + 编译
tools/sccache_env.sh build -t all       # 编全部目标
tools/sccache_env.sh build --fresh      # 删掉 build 目录重新来
```

### 缓存放在哪

默认全在 `$HOME/.cache/KsanaLLM` 下，通常不用管，只需要填 Redis 那一对变量。

```
$HOME/.cache/KsanaLLM/
├── sccache/    编译缓存（本地磁盘，每个用户一份）
├── deps/       第三方依赖（可以多人共享）
└── triton/     Triton 生成的 kernel（可以多人共享）
```

| 变量 | 默认值 | 什么时候要改 |
|---|---|---|
| `KSANA_CACHE_ROOT` | `$HOME/.cache/KsanaLLM` | 想让所有人共用一份 deps 和 triton 时 |
| `SCCACHE_DIR` | `$HOME/.cache/KsanaLLM/sccache` | 基本不用改 |
| `SCCACHE_CACHE_SIZE` | `256G` | 磁盘紧张时调小 |
| `KSANA_DEPS_DIR` | `$KSANA_CACHE_ROOT/deps` | 单独指定依赖位置 |
| `KSANA_TRITON_KERNEL_PATH` | `$KSANA_CACHE_ROOT/triton` | CMake 自动追加 `/sm<SM>`，一般不用改，见 2.4 |

配置读取顺序：`/etc/KsanaLLM/sccache.env` → `~/.config/KsanaLLM/sccache.env`，后者覆盖。
CMake 自己也认 `KSANA_CACHE_ROOT`，所以只要这个变量在环境里，手写 cmake 也会落到对应目录。

## 二、原理

### 2.1 缓存的是什么

| 缓存 | 粒度 | 存在哪 | 省掉什么 |
|---|---|---|---|
| sccache | 单个编译单元（`.o` / cubin / PTX） | 本地磁盘 + Redis | gcc/nvcc 重新编译 |
| Triton 产物 | 一整个 kernel job 的目录（cubin + json） | 本地磁盘 + Redis | Python 启动、`--tune`、ptxas |
| 依赖外置 | 第三方库与头文件 | `KSANA_DEPS_DIR` | 删 build 后重新下载构建（约 370s） |

Triton 那一段不进 sccache：它是 Python JIT，不是编译器，sccache 只能包住里面的 ptxas
（每个 kernel 0.04 秒），真正的成本是进程启动和自动调优。所以单独做了产物级缓存。

### 2.2 key 怎么组织

**sccache** 的键由「预处理后的源码 + 编译命令行」算出来，这两样原始形态都含着绝对路径。
要让不同目录、不同机器算出同一个键，必须同时做三件事：

| 机制 | 谁提供 | 作用 |
|---|---|---|
| `launcher` + `-ffile-prefix-map` | `cmake/ccache.cmake` | 去掉命令行、DWARF、`__FILE__` 里的源码根 |
| `basedirs` | `tools/sccache_env.sh` 写的 conf | 剥掉 `-I`、`-isystem`、行标记的前缀 |
| `hash_working_directory = false` | 同一份 conf | 否则绝对 cwd 进键，basedirs 失效 |

实测：只做前两项命中率 0%，三项齐了 100%。

除了路径，进键的还有编译器本身的摘要和工具链版本。所以 gcc 12 和 gcc 13、gcc 和 clang
互不共享；`-gencode`、`-DHAS_SM9x` 也进键，不同 SM 天然分槽。

**Triton 产物** 的键是源码 md5 + 命令行 + 环境变量（路径归一化成 `<SRC>` / `<OUT>`）
+ GPU 算力 + 驱动版本 + `KSANA_TRITON_CACHE_VERSION`。归一化那一步是关键：
产物实际存在哪个目录不影响命中，所以换目录、换机器、换用户都能取到同一份。

### 2.3 怎么共享

先说结论：

- **同一个人换目录编译：不用配置，直接命中。**
- **不同用户（`$HOME` 不同）：必须让共享路径字面一致，否则 C/C++ 一行都不命中。**

原因是 2.2 里那个前缀剥离只对 basedir 覆盖的范围有效。编译时 launcher 会把当前
checkout 根作为 `SCCACHE_BASEDIRS` 传给 sccache，所以 `/A/KsanaLLM/src/x.cpp` 和
`/B/KsanaLLM_2/src/x.cpp` 剥完都是 `src/x.cpp`，目录名叫什么都无所谓。

但 `/root/...` 和 `/data1/zezhao/...` 剥不掉，它们是不同的字符串。实测只差这一个
路径时，C/C++ 命中率从 99.8% 掉到 0.39%。

#### 一个 MR 一个目录，为什么不用改配置或重启

sccache 的 server 是**每用户单例**，只在启动时读一次 basedirs。旧的做法是让 server
的 basedirs 覆盖所有 checkout，于是每出现一个新目录都要改配置并重启——重启还会打断
别人正在跑的编译。

**sccache 0.21.0 起支持 per-compile basedirs**（[mozilla/sccache#3065](https://github.com/mozilla/sccache/pull/3065)）：
`SCCACHE_BASEDIRS` 从每次编译自己的环境读取，覆盖 server 的值。仓库的
`cmake/ccache.cmake` 把 launcher 设成

```
env SCCACHE_BASEDIRS=<当前 checkout 根> sccache
```

所以每个 checkout 自动用自己的根归一化，server 是谁先起的、basedirs 是什么都不影响，
Redis 照常共享。实测：server 的 basedirs 指向一个无关目录，两个 checkout 各自编译，
第一个 miss、第二个 **hit**，全程没有重启 server。

因此**版本必须 >= 0.21.0**。低版本只会让「最先启动 server 的那个 checkout」生效，
其余全部静默 miss（各自看 stats 都正常，很难排查）。`tools/sccache_env.sh ensure`
会校验版本，不匹配就装官方二进制（带 sha256 校验），固定装到 **`/usr/local/bin`**
（没有写权限时才回退到 `$KSANA_CACHE_ROOT/bin` 并前置到 PATH），所以不用配 PATH。

如果原来那份装在 conda env 里，升级后当前 shell 可能仍缓存着旧路径而报
`No such file or directory`——这是 bash 的命令哈希，执行 `hash -r` 或新开一个
shell 即可，脚本也会提示。

多用户共享的配法，管理员写一次：

```bash
# /etc/profile.d/ksanallm-sccache.sh
export KSANA_CACHE_ROOT=/data1/cache/KsanaLLM
export SCCACHE_REDIS_ENDPOINT=redis://<host>:<port>
export SCCACHE_REDIS_PASSWORD='<password>'
```

目录要让所有人能读，首次填充依赖的人还需要写权限：

```bash
sudo mkdir -p /data1/cache/KsanaLLM
sudo chgrp <共享组> /data1/cache/KsanaLLM
sudo chmod 2775 /data1/cache/KsanaLLM
```

放 `/etc/profile.d` 而不是只写 `~/.config/KsanaLLM/sccache.env`：后者只有脚本会读，
而 `init` 是子进程，它 export 的变量回不到你的 shell；手写 cmake 读的是当前环境。

各项内容的共享范围：

| 内容 | 换目录 | 换用户 | 前提 |
|---|---|---|---|
| Triton 生成的 kernel | 能 | 能 | 产物存在 Redis 里全局可取；C/C++ 要命中还要求路径字面相同 |
| 第三方依赖 | 能 | 能 | `-I` 路径字面相同 |
| C/C++ 目标文件 | 能 | 能 | 同上，且工具链一致 |
| CUDA / CUBIN / PTX | 能 | 能（实测 84%） | 命令行里基本不含这些路径 |
| 最终链接 | 不能 | 不能 | 链接不受 sccache 管 |

要吃到别人的缓存，六条硬要求：

1. `build` 目录同名。`build` 对 `build` 可以，`build2` 不行。
2. `KSANA_CACHE_ROOT`（或单独设的 deps / triton）在所有使用者上字面相同。
3. 生成器一致。依赖的子构建记住自己用的生成器，Ninja 和 Makefiles 混用会报
   `generator does not match`。
4. 编译器一致。见 2.2，键里含编译器摘要。
5. 其余工具链一致：Python、CUDA、torch、glibc，连补丁号都要一致。实测只差 Python
   补丁版本（3.10.20 vs 3.10.15），`pyconfig.h` 内容就变了，跨机命中掉到 55.7%。
6. 编译参数一致。`-DSM` 要相同；`WITH_TESTING` 会给所有源文件加
   `-fprofile-arcs -ftest-coverage`，开与不开等于两套完全不同的缓存。

### 2.4 SM 相关

sccache 不用按 SM 配，`-gencode` 和 `-DHAS_SM9x` 都进键了。

但 **Triton 产物目录必须一个 SM 一个**。判断「kernel 已经生成过」只看 kernel 源码的 md5，
里面不含架构；生成器又只在它实际跑的那张卡上编译。共用目录的结果是一个 SM 复用了另一个
SM 的 cubin，运行时要么报 `Ambiguous triton kernel artifact`，要么加载到架构不匹配的 kernel。

**这一点已经由路径自动保证**，不需要手工配。CMake 会在产物目录里插入 `/sm<SM>` 段：

```
sm90a      -> $KSANA_CACHE_ROOT/triton/sm90/triton_kernel_files
sm120      -> $KSANA_CACHE_ROOT/triton/sm120/triton_kernel_files
80,86,89   -> $KSANA_CACHE_ROOT/triton/sm80-86-89/triton_kernel_files
```

所以同一台机器编两种架构，各自落各自的目录，不会互相污染。运行时按当前卡的
compute capability 找对应子目录，扁平布局（老目录）也仍然兼容。

单架构机器想回到不分目录的旧布局，设 `KSANA_TRITON_NO_SM_SUFFIX=1`。

另外 SM90 和 SM120 不能共用一个 build 目录，CMake 直接 FATAL_ERROR——两者的 DeepGEMM
API 不兼容。

### 2.5 Triton 产物缓存的开关

默认开着，端点跟着 sccache 用同一个 Redis，出错只打一行日志、不影响编译。
命中时日志里会出现：

```
[triton-gen] [10:22:31] CACHE kda GPU=0 0.4s artifacts=12 (generator skipped)
```

| 变量 | 默认 | 用途 |
|---|---|---|
| `KSANA_TRITON_CACHE` | `on` | 设 `off` 完全关闭 |
| `KSANA_TRITON_CACHE_DB` | `1` | 和 sccache 的 DB 0 隔开 |
| `KSANA_TRITON_CACHE_TTL` | `0` | 秒；0 表示不过期 |
| `KSANA_TRITON_CACHE_UPLOAD` / `_DOWNLOAD` | `1` | 只读节点关 upload，只写节点关 download |
| `KSANA_TRITON_CACHE_MAX_BYTES` | `512MiB` | 单条上限，超了不上传 |
| `KSANA_TRITON_CACHE_VERSION` | `1` | **升级 Triton 后手动加 1** |

最后一条要留意：键里没有 Triton 二进制本身的摘要，升级后不手动加这个数，会取到旧版本
生成的 cubin。

## 三、验证数据

H20 / 384 核 / `-j96`。多组完全独立的源码树，只共用 Redis 和依赖目录。

### 生成器与依赖目录：同机三组对照

同一份代码、同一台机器、同样的缓存，只改生成器和依赖目录：

| | 生成器 | 依赖目录 | configure | 编译 | 端到端 | 命中 | C/C++ 命中 |
|---|---|---|---|---|---|---|---|
| t1 | Makefiles | 已热 | 84s | 244s | **328s** | 98.89% | 99.73% |
| t3 | Ninja | 已热 | 90s | 215s | **305s** | 98.98% | 100% |
| t2 | Ninja | **新建** | 424s | 692s | **1116s** | 23.22% | 0.80% |

三件事：

1. **Ninja 只快 7%**（305 vs 328s）。热编译时大头是链接，不是编译调度，换生成器的收益远小于
   直觉。真要用就用，但别指望时间大幅下降。
2. **换依赖目录的代价是 3.4 倍**（1116s）。新目录 = 全新 `-I` 路径 = C/C++ 缓存键全变
   （命中 0.80%），还要重新构建 4 G 多依赖。**把 `KSANA_DEPS_DIR` 定死，别为了换生成器
   而换它。**
3. 注意 t2 的 CUDA(Device code) 命中仍有 78%——CUDA 的命令行里不含这些 `-I` 路径，所以
   只有 C/C++ 被拖累。整体 23% 是两个部分加权的结果，不是「缓存完全没生效」。

### 热编译的时间都花在哪

t3（305s）拆开：

| 环节 | 耗时 | 能否用缓存省掉 |
|---|---|---|
| configure（cmake 自身） | 90s | 部分：原地重配只要 18s，删 build 目录才 90s |
| 编译（98.98% 命中） | ~125s | 已接近下限 |
| 链接 `libtorch_serving.so`（4.2G） | **86.9s** | 不能 |

纯链接单独实测 **86.9s**，占热编译的 28%。它不受 sccache 影响，是端到端的上限所在。
`make -j96` 那次 244s 比 Ninja 的 215s 多 29s，主要差在调度与依赖遍历。

### 删 build 目录 vs 原地重配

| 场景 | configure |
|---|---|
| 删掉 build 目录重建（依赖已热） | 84~90s |
| 原地重配（build 目录还在） | **17.8s** |

差别来自两类一次性动作：`csrc/external/` 下那几个旧式 `FetchContent_Populate` 会在新
build 目录里重新 clone（约 42s），以及 CUTLASS 的 `pip install -e .` 在整次 configure 里
会跑 6 次（原地重配 0 次）。**没必要时不要删 build 目录**，`--fresh` 只用于真的要重来。

### 带 Test 的完整编译（Ninja，2387 个目标）

| 场景 | configure | build | 端到端 | 总命中 | C/C++ |
|---|---|---|---|---|---|
| 冷机，Triton 也是冷的 | 3758s | 656s | 73m34s | 2.9% | 1.2% |
| 另一台机器，Triton 产物目录不同 | 117s | 513s | 10m30s | 62.9% | 0.39% |
| 另一台机器，产物目录相同 | 97s | 294s | 6m31s | 99.0% | 99.8% |

中间那行就是 2.3 说的坑：Triton 全命中了，但 C/C++ 因为路径差一个字符全线 miss，
62.9% 是 CUDA 97% 和 C/C++ 0% 加权出来的假象。

### 手写 cmake（Makefiles，`-DSM=90a`，不开 Test）

| 场景 | configure | make | 端到端 | 总命中 |
|---|---|---|---|---|
| 冷机，依赖也要重新构建 | 445s | 966s | 23m31s | 1.97% |
| 同用户换目录 | 99s | 214s | 5m13s | 98.98% |
| 换用户，各自独立的 `$HOME` | 459s | 662s | 18m41s | 55.2%（C/C++ 仅 2.68%） |
| 换用户 + 共享 `KSANA_CACHE_ROOT` | 97s | 单文件验证直接命中 | — | — |

### 按环节拆开

| 环节 | 冷机 | 热机 |
|---|---|---|
| 拉取并构建依赖 | ~370s | ~0 |
| cmake 配置（含 CUTLASS 代码生成） | ~97s | ~97s |
| Triton kernel 生成 | 3289s | 20s |
| C/C++ + CUDA 编译 | 594s | 227s |
| 链接 4.3GB 的 `libtorch_serving.so` | 62s | 67s |

链接是最后一段串行操作，冷热一样。这是端到端加速比（4.7~11 倍）低于纯编译加速比
（5 倍以上）的原因。

### 一次全量编译产生多少缓存

| 项 | 大小 |
|---|---|
| sccache 本地磁盘 | 5.9G（4724 个文件） |
| sccache Redis | 3082~3505 条 |
| Triton 产物 | 260M 磁盘 / 255 MiB Redis（20 条，最大 118.5MB） |
| 第三方依赖 | 4.1~5.1G |

按这个量级，256G 的本地缓存能放几十棵不同的代码树。

## 四、不命中怎么办

### 4.1 先看命中率

```bash
tools/sccache_env.sh stats          # 当前窗口的计数 + 分层
tools/sccache_env.sh stats --zero   # 归零，下一次构建的 stats 就是这一次的
```

**`stats` 显示的是累计值**（自上次归零 / server 启动以来），不是"刚才这次构建"。
连跑几次热构建会把冷编译的 miss 稀释掉，看起来像命中率偏低。

要看单次构建的命中率，构建前先归零：

```bash
tools/sccache_env.sh stats --zero
ninja -j96
tools/sccache_env.sh stats
```

用 `tools/sccache_env.sh build` 则不用管，它自己会先归零。

它等价于 `sccache --show-stats`，但只挑关键几行。手工看时：

```bash
sccache --show-stats | grep -E "Cache hits|Cache misses|Cache hits rate|L[01] \("
```

### 一次 init，之后不用再管

`tools/sccache_env.sh init` 只需要跑**一次**（每台机器一次）。之后无论开多少新
shell、重新登录多少次，直接 `cmake`/`ninja` 都会用上完整配置——包括共享 Redis 和
配好的 L0 目录。

原理：`init` 把后端设置（两级缓存链、磁盘目录与上限、Redis 地址密码）写进 sccache
的默认配置文件 `~/.config/sccache/config`。仓库的 launcher 只给每次编译带
`SCCACHE_BASEDIRS`（当前 checkout）和 `SCCACHE_IDLE_TIMEOUT`，**故意不带
`SCCACHE_CONF`**——那个变量会整份替换 server 的配置，带上反而会把后端设置挡掉。

实测（`env -i` 干净环境，不 source、不 init、server 未运行）：

```
第一次编译 → server 自动拉起
Cache location   Multi-level (2 levels)
  L0 (disk)      /root/.cache/KsanaLLM/sccache
  L1 (redis)     redis, name: <host>:<port>
Base directories /当前/checkout/
Max cache size   256 GiB
第二次编译 → Cache hits 1 / misses 0
```

什么时候需要重跑 `init`：

| 情况 | 需要吗 |
|---|---|
| 新开 shell、重新登录 | 不用 |
| 删了新 checkout 的 build 目录 | 不用（launcher 每次 configure 重新生成） |
| 改了 Redis 地址/密码、缓存根目录 | 要（它会重写配置并重启 server） |
| 新机器第一次用 | 要 |
| 升级 sccache | 要（`ensure` + `init`） |

> **计数全是 0 通常不是缓存失效。** sccache 的计数器属于 server 进程：server 退出
> （默认空闲 10 分钟 `SCCACHE_IDLE_TIMEOUT`，或重启、重跑 `init`）后就归零。
> 缓存条目还在磁盘和 Redis 里，随便编一次就会重新计数。
> `tools/sccache_env.sh stats` 在遇到这种情况时会直接报出缓存条目数，避免误判。
>
> 仓库的 launcher 现在会带 `SCCACHE_CONF` 和 `SCCACHE_IDLE_TIMEOUT=86400`，
> 所以即使 server 被重启或被某个编译顺手拉起，它读到的仍是完整配置
> （`hash_working_directory = false`、配置的磁盘上限），不会退回默认值。

重点看**按语言拆开的**命中率（`Cache hits rate (C/C++)`、`(CUDA)`、`(CUBIN)`）。
总体命中率会被加权掩盖：CUDA 97% 加上 C/C++ 0%，算出来是 62.9%，看起来「一半命中」，
实际 C++ 一个都没命中。

Triton 那边看编译日志里的汇总行：

```
[triton-gen] artifact cache: hit=0 miss=20 stored=20 skipped=0 error=0
```

### 4.2 最常见的四种不命中

| 现象 | 原因 | 处理 |
|---|---|---|
| C/C++ 全 miss，CUDA 正常 | 某个绝对路径两端不一致，最典型是 `KSANA_TRITON_KERNEL_PATH` 或 deps 目录 | 见 4.4 |
| 全部 miss，第一次编译 | 正常，缓存里还没有这些条目 | 编一次就有了 |
| **换到新目录后全 miss** | sccache 版本 < 0.21，没有 per-compile basedirs | 升到 0.21.0+，见 2.3 |
| 突然从 99% 掉到 0 | build 目录名变了（`build2`、带日期） | 沿用原来的目录名 |
| 换机器后 C/C++ 掉一半 | 工具链版本不一致（常是 Python 补丁号，或 sccache 版本不同） | 统一版本 |

`L1 (redis) hits` 恒为 0 **不是故障**：L0 命中的请求不会再问 Redis，只有在 L0 未命中
的请求才落到 L1。要看共享是否生效，看 L0 未命中那部分在 L1 的命中，或直接对比
两台机器的总命中率。

`sccache_env.sh init` 会把 basedirs 同时写进 `~/.config/sccache/config`，这是 sccache
的默认配置路径，所以即使 server 被自动拉起（崩溃、重启、`--stop-server`）也能读到配置。
多个 checkout 各自 init 时写的是并集，不会互相覆盖。

### 4.3 确认环境对不对

```bash
tools/sccache_env.sh doctor
```

它检查的是 **server 侧** 解析到的 basedirs，必须非空。注意别被 client 侧迷惑：
`sccache --show-stats` 里的 `Base directories` 永远是 `(none)`，那是正常的。

### 4.4 定位到具体参数

1. 比对两端的编译命令行。把各自 basedir 换成同一个占位符后应该 diff 无输出：
   ```bash
   cd build && ninja -t commands <target>.o | tail -1 | tr ' ' '\n' | sort
   ```
2. 直接看 sccache 算出来的键：
   ```bash
   SCCACHE_NO_DAEMON=1 SCCACHE_LOG=debug <完整编译命令> 2>&1 \
     | grep -E "Hash key|parse_arguments"
   ```
   两端键不同的话，逐个删参数试：删掉哪个之后键相同了，哪个就是元凶。
   `TRITON_KERNEL_PATH` 当初就是这么找出来的。
3. 看预处理输出。把 `-o` 换成 `-E`，再 `grep '^# [0-9]* "'`。如果只有行标记里的绝对路径
   不同，说明 basedirs 没生效，回到 4.3。

### 4.5 环境陷阱

**`SCCACHE_REDIS` 必须删掉。** 这是 0.9 之前的变量名，0.20 的 server 会拒绝启动，
报 `` `username`, `password` and `db` has no effect when `url` is set ``。配了 launcher
之后就是每个编译都失败。现在用 `SCCACHE_REDIS_ENDPOINT`，脚本会自动 `unset` 旧变量。

**`LD_PRELOAD` 会坑 configure，但不影响 sccache。** sccache 是静态链接的，实测全程带着
这个变量照样 100% 命中。受影响的是 conda 的 python：`import ssl` 失败，CUTLASS 那边的
`pip install -e .` 就中断了。而 `git-remote-https` 又依赖同一个库，所以不能全局删，只能给
python 单独去掉。脚本在 configure 期间会临时 `unset` 它。

**本地缓存必须放在本地盘。** 多台机器共用一个目录会互相踩，sccache 只支持单个 server 访问
本地缓存。跨机共享靠的是 Redis 那一层。

**生成器混用**：默认依赖目录已按生成器分开（`deps` / `deps-ninja`），所以 Makefiles 和
Ninja 并存不会冲突。但若显式把 `KSANA_DEPS_DIR` 指向同一份，混用就会报
`generator does not match the generator used previously`——删掉那份依赖目录重建即可，
或去掉 `KSANA_DEPS_DIR` 让它自动分开。

### 4.6 关掉，以及哪些环节本来就不受益

关掉：`-DKSANA_USE_SCCACHE=OFF`。

| 省不了的环节 | 原因 |
|---|---|
| 最终链接 | 4.3GB 的 so，纯链接 57~72s，冷热一样 |
| cmake 重新配置 | 源码变动就触发，约 75s |
| 依赖首次下载构建 | 一次性约 370s，之后所有 build 目录共享 |
| 依赖下载的日志空转 | FetchContent 有 stamp，第二次起仍会打 `Performing download step`，紧接着 `Avoiding repeated git clone`，不联网 |
