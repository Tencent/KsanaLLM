#!/usr/bin/env bash
# Copyright 2026 Tencent Inc. All rights reserved.
#
# sccache 加速编译环境配置脚本。
#
# 用法：
#   . tools/sccache_env.sh            # 配置环境（必须 source，否则变量不会留在当前 shell）
#
#   tools/sccache_env.sh init         # 一次性初始化：装组件 → 写配置 → 起 server（之后手写 cmake 即可）
#   tools/sccache_env.sh build        # 一键编译：环境 → configure → server → 编译 → 命中率
#   tools/sccache_env.sh build -t all # 编译全部目标
#   tools/sccache_env.sh build --clean   # 先 ninja -t clean 再全量编（sccache 仍生效，约 136s）
#   tools/sccache_env.sh build --fresh   # 删掉 build 目录重配（保留外置依赖与 sccache）
#   tools/sccache_env.sh build -j 128 -s 90   # 并行度与算力（-s 省略则自动探测，多花 42s）
#   tools/sccache_env.sh build -n        # 只打印将要执行的命令
#   tools/sccache_env.sh build -h        # 全部参数
#
#   tools/sccache_env.sh ensure       # 幂等检查并安装 sccache / redis-cli / ninja
#   tools/sccache_env.sh doctor       # 检查环境是否就绪
#   tools/sccache_env.sh stats        # 查看命中率
#   tools/sccache_env.sh clean-local  # 只清本机 L0 磁盘缓存（不动共享 Redis）
#
# 为什么需要这个脚本：sccache 的基于目录（basedirs）不等于命令行参数，
# 编译器的 launcher 只能是一个裸命令、不能带环境变量，所以 basedirs 和
# 远端 cache 只能通过配置文件 / 环境变量传给 sccache server。cmake/ccache.cmake
# 负责生成那份配置，本脚本负责把它和环境一起准备好。
#
# 可覆盖的环境变量（也可以写在 ~/.config/KsanaLLM/sccache.env，本脚本会 source：
#   SCCACHE_CONF                生成好的 sccache 配置路径（cmake 会打印这个路径）
#   SCCACHE_REDIS_ENDPOINT      共享 L1，形如 redis://host:port 或 host:port
#   SCCACHE_REDIS_PASSWORD      Redis 密码
#   SCCACHE_DIR                 本机 L0 磁盘缓存目录（必须是本地盘）
#   SCCACHE_CACHE_SIZE          本地缓存上限，默认 256G，只能是 256G 这种写法
#   SCCACHE_MULTILEVEL_CHAIN    层级，默认 disk,redis
#   KSANA_SCCACHE_BASEDIR       cmake 用；每台机器填自己的根目录

set -u

_KSANA_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" && pwd)
_KSANA_REPO_ROOT=$(cd -- "$_KSANA_SCRIPT_DIR/.." && pwd)

# 配置文件，不随仓库分发。顺序：系统级 → 用户级（用户级覆盖系统级）。
# /etc/KsanaLLM/sccache.env 由管理员写一次，所有人自动拿到同一套 deps/triton 路径，
# 这是多用户共享缓存的关键：这两个路径会进编译命令行，各用户 $HOME 不同就全 miss。
for _ksana_cfg in /etc/KsanaLLM/sccache.env \
                  "$HOME/.config/KsanaLLM/sccache.env" \
                  "$HOME/.config/ksana/sccache.env"; do
  if [ -f "$_ksana_cfg" ]; then
    # shellcheck disable=SC1091
    . "$_ksana_cfg"
  fi
done
unset _ksana_cfg

# ---------------------------------------------------------------------------
# 1. 清理这个环境里有毒的变量
# ---------------------------------------------------------------------------
# SCCACHE_REDIS 是 sccache 0.9 之前的变量名，0.20 的 server 会拒绝启动：
#   "`username`, `password` and `db` has no effect when `url` is set"
# 一旦失败，走 launcher 的每个编译都会报错、整个构建中断。
unset SCCACHE_REDIS
if [ -n "${SCCACHE_REDIS_PASSWORD:-}" ] && [ -z "${SCCACHE_REDIS_ENDPOINT:-}" ]; then
  _ksana_warn="检测到 SCCACHE_REDIS_PASSWORD 但没有 SCCACHE_REDIS_ENDPOINT；
  请把地址写进 SCCACHE_REDIS_ENDPOINT（形如 redis://host:port）。"
fi

# 除 Redis 地址与密码外，其余全部给默认值：只填账号密码就能用上 sccache。
# 所有缓存的根都落在 $HOME/.cache/KsanaLLM 下（本地盘，多机不能共用同一目录）。
# 这里直接用 $HOME 而不走 XDG_CACHE_HOME：下面每一项的绝对路径都会进入编译命令，
# 只有所有机器字面完全一致，跨机缓存才命中。$HOME 相同即可自动满足，
# 不同就用 KSANA_CACHE_ROOT 显式指到公共路径。
export KSANA_CACHE_ROOT="${KSANA_CACHE_ROOT:-$HOME/.cache/KsanaLLM}"

# 本地 L0 磁盘缓存。故意跟 $HOME 而不是 KSANA_CACHE_ROOT 走：两个用户共用一个
# L0 目录会让两个 sccache server 同时写同一份磁盘缓存（官方只支持单 server），
# 而 KSANA_CACHE_ROOT 恰恰常常被指到公共盘给多用户共享 deps/triton。
export SCCACHE_DIR="${SCCACHE_DIR:-$HOME/.cache/KsanaLLM/sccache}"
export SCCACHE_CACHE_SIZE="${SCCACHE_CACHE_SIZE:-256G}"
export SCCACHE_MULTILEVEL_CHAIN="${SCCACHE_MULTILEVEL_CHAIN:-disk,redis}"

# 第三方依赖外置目录：放在 build 目录之外，本机所有 build 目录共用一份。
# 实测删掉 build 目录后 configure 从 485s 降到 92s。
#
# 故意【不】给默认值：依赖目录必须按生成器分开。每个 FetchContent 子构建把自己用的
# 生成器记在各自的 CMakeCache 里，Makefiles 建过的目录换成 Ninja 会直接报
#   generator : Ninja does not match the generator used previously: Unix Makefiles
# 脚本一旦 export 这个变量，cmake 就用它、不再按生成器推导，于是 ninja 用户开箱即错
# （实测：文档推荐 -G Ninja，在已有 Makefiles 依赖的机器上直接 configure 失败）。
#
# 所以只导出 KSANA_CACHE_ROOT，由 cmake 推导成
#   $KSANA_CACHE_ROOT/deps            （Makefiles，沿用既有缓存）
#   $KSANA_CACHE_ROOT/deps-ninja      （Ninja）
# 要强制共用某一份（例如团队统一生成器）时，才在外部 export 这个变量。
if [ -n "${KSANA_DEPS_DIR:-}" ]; then
  export KSANA_DEPS_DIR
fi

# Triton/TileLang kernel 产物目录。
#
# 故意【不】export KSANA_TRITON_KERNEL_PATH：CMakeLists.txt 里 env 分支按设计
# 原样使用调用方给的路径、不追加 /sm<SM>（CI 把它指向 build/，tarball 解到的是
# 扁平目录，追加会让生成器写到另一个空目录）。所以脚本一旦 export 它，就等于
# 永远走 env 分支、SM 段永不生效——实测默认用法下产物全落在
# $KSANA_CACHE_ROOT/triton/triton_kernel_files，SM90 和 SM120 会互相覆盖。
#
# 只给 KSANA_CACHE_ROOT，让 cmake 自己推导成
# $KSANA_CACHE_ROOT/triton/sm<SM>/triton_kernel_files，SM 隔离才真正生效。
# 要显式指定位置（CI、或自己分架构）时才在外部 export 这个变量。
mkdir -p "$KSANA_CACHE_ROOT/triton" 2>/dev/null || true

mkdir -p "$SCCACHE_DIR" 2>/dev/null || true
[ -n "${KSANA_DEPS_DIR:-}" ] && mkdir -p "$KSANA_DEPS_DIR" 2>/dev/null

# ---------------------------------------------------------------------------
# 1.5 写 sccache 配置并让 server 读它
# ---------------------------------------------------------------------------
# server 是每用户单例，只在启动时读一次 SCCACHE_CONF。cmake 也会生成一份配置，
# 但它活在 build 目录里、要用户手动 source 才生效——手动 cmake 的流程太绕。
# 这里由脚本直接写下配置并导出 SCCACHE_CONF，于是：
#   export SCCACHE_REDIS_ENDPOINT / SCCACHE_REDIS_PASSWORD
#   tools/sccache_env.sh init          # 一次
#   之后的任何 cmake / ninja 都自动走缓存
# basedirs 决定「跨机器能不能命中」：它把本机绝对路径剥成相对后缀，两台机器剥完
# 一样才共享。默认取 checkout 根：source 与 repo 内的 build/ 都被覆盖，而且两台
# 机器目录名不同（KsanaLLM 与 KsanaLLM_test2）也会剥成同样的后缀。
# build 目录放在 repo 之外时，把 KSANA_SCCACHE_BASEDIR 设成它们的公共父目录。
# 把 256G / 512M / 纯字节 换算成配置文件要的整数。解析不了就返回空，让调用方省略该项。
_ksana_size_bytes() {
  local v="$1" num unit
  [ -n "$v" ] || return 0
  case "$v" in
    *[0-9][Gg]) num=${v%[Gg]}; unit=1073741824 ;;
    *[0-9][Mm]) num=${v%[Mm]}; unit=1048576 ;;
    *[0-9][Kk]) num=${v%[Kk]}; unit=1024 ;;
    *[0-9])     num=$v;       unit=1 ;;
    *) return 0 ;;
  esac
  case "$num" in *[!0-9]*) return 0 ;; esac
  echo $(( num * unit ))
}

# 生成配置文件里「除了 basedirs 之外」的部分：后端链、磁盘目录与上限、Redis。
#
# 为什么必须写进文件：这些设置原先只经环境变量传给 sccache server，而 server 是
# 每用户单例。新开的 shell 里没有这些变量时，自动拉起的 server 就只用默认值——
# L0 落到 ~/.cache/sccache（我们攒的缓存完全看不到）、Redis 干脆不接。实测：
# 干净环境里直接编译，basedirs 对（launcher 带了 SCCACHE_CONF），但
# `Cache location` 只有 Local disk，路径是 ~/.cache/sccache。
_ksana_conf_backends() {
  local chain="${SCCACHE_MULTILEVEL_CHAIN:-disk,redis}"
  local chain_toml="" c
  local -a items
  IFS=',' read -r -a items <<<"$chain"
  for c in "${items[@]}"; do
    c=$(printf '%s' "$c" | tr -d '[:space:]')
    [ -n "$c" ] || continue
    # 没配 Redis 时把 redis 从链里去掉，否则 sccache 启动会报
    # "specified in SCCACHE_MULTILEVEL_CHAIN but not configured"
    if [ "$c" = "redis" ] && [ -z "${SCCACHE_REDIS_ENDPOINT:-}" ]; then
      continue
    fi
    if [ -z "$chain_toml" ]; then chain_toml="\"$c\""; else chain_toml="$chain_toml, \"$c\""; fi
  done
  [ -n "$chain_toml" ] || chain_toml="\"disk\""

  cat <<EOF

[cache.multilevel]
# 两级：本机磁盘 L0 + 共享 Redis L1。写进文件而不是只靠环境变量，这样任何
# shell 里自动拉起的 server 都能读到（见 _ksana_conf_backends 的说明）。
chain = [$chain_toml]

[cache.disk]
dir = "${SCCACHE_DIR:-$KSANA_CACHE_ROOT/sccache}"
$(local _sz; _sz=$(_ksana_size_bytes "${SCCACHE_CACHE_SIZE:-256G}"); [ -n "$_sz" ] && echo "size = ${_sz}")

[cache.disk.preprocessor_cache_mode]
# Required: with this true the absolute working directory is part of the key,
# so basedirs cannot make two checkouts agree.
hash_working_directory = false
EOF
  if [ -n "${SCCACHE_REDIS_ENDPOINT:-}" ]; then
    local ep="${SCCACHE_REDIS_ENDPOINT}"
    # 配置文件要裸 host:port，不认 redis:// 前缀和 /db 后缀
    ep="${ep#redis://}"; ep="${ep#rediss://}"; ep="${ep%%/*}"
    cat <<EOF

[cache.redis]
endpoint = "${ep}"
EOF
    [ -n "${SCCACHE_REDIS_PASSWORD:-}" ] && printf 'password = "%s"\n' "${SCCACHE_REDIS_PASSWORD}"
  fi
}

_ksana_write_conf() {
  local dirs="${KSANA_SCCACHE_BASEDIR:-$_KSANA_REPO_ROOT}"
  local one
  local toml=""
  local IFS=':'
  for one in $dirs; do
    [ -n "$one" ] || continue
    case "$one" in
      /*) ;;
      *)   one="$_KSANA_REPO_ROOT/$one" ;;
    esac
    if ! one=$(cd -- "$one" 2>/dev/null && pwd); then
      echo "[WARN] basedir 不存在，已忽略: $one" >&2
      continue
    fi
    if [ "$one" = "/" ]; then
      echo "[WARN] basedir 不能是 /，已忽略（否则不相干的项目会串缓存）" >&2
      continue
    fi
    local esc=${one//\\/\\\\}
    esc=${esc//\"/\\\"}
    if [ -z "$toml" ]; then toml="\"$esc\""; else toml="$toml, \"$esc\""; fi
  done
  if [ -z "$toml" ]; then
    echo "[WARN] 没有可用的 basedir，sccache 缓存不会命中（不能是 /）" >&2
    return 1
  fi

  local conf_dir="$KSANA_CACHE_ROOT/conf"
  mkdir -p "$conf_dir" 2>/dev/null || true
  local tag; tag=$( (printf '%s' "$_KSANA_REPO_ROOT" | md5sum 2>/dev/null || printf '%s' "$_KSANA_REPO_ROOT" | md5) | cut -d' ' -f1)
  local conf="$conf_dir/sccache_${tag}.conf"
  # 幂等：内容一致就不碰文件（mtime 也不变），不重启 server、不清任何缓存。
  local tmp="${conf}.tmp.$$"
  {
    cat <<EOF
# Generated by tools/sccache_env.sh for $_KSANA_REPO_ROOT
# A checkout shares an entry with another checkout only when the path suffix
# left after stripping a base directory is identical.
basedirs = [$toml]
EOF
    _ksana_conf_backends
  } > "$tmp"
  if cmp -s "$tmp" "$conf" 2>/dev/null; then
    rm -f "$tmp"
  else
    mv -f "$tmp" "$conf"
    _ksana_conf_changed=1
  fi

  # 兜底：server 是单例、只在启动时读 SCCACHE_CONF。若它被自动拉起（崩溃、
  # 重启、--stop-server），而当前 shell 没有 SCCACHE_CONF，新 server 就只有
  # 空 basedirs，之后所有编译静默 0% 命中直到有人重跑 init。
  # sccache 默认会读 $XDG_CONFIG_HOME/sccache/config，把 basedirs 写进去就能让
  # 自动拉起的 server 也拿到配置。多个 checkout 各自跑 init 时不能互相覆盖，
  # 所以维护一份「登记过的根」清单，写并集。只覆盖本脚本自己生成的文件。
  #
  # CI 里多个 job 并发：兜底文件会被互相覆盖，roots.list 也会无限增长，而且每个
  # job 有自己的 server 端口和 conf，用不到兜底。设 1 整段跳过（含 roots.list）。
  local default_conf=""
  if [ "${KSANA_SCCACHE_NO_GLOBAL_CONF:-0}" = "1" ]; then
    default_conf=""
  elif [ -n "${XDG_CONFIG_HOME:-}" ]; then
    default_conf="$XDG_CONFIG_HOME/sccache/config"
  elif [ -n "${HOME:-}" ]; then
    default_conf="$HOME/.config/sccache/config"
  fi

  if [ -n "$default_conf" ]; then
    local reg="$conf_dir/roots.list"
    local _reg_tmp="$reg.tmp.$$"
    {
      cat "$reg" 2>/dev/null
      local IFS=':'
      for one in $dirs; do
        [ -n "$one" ] || continue
        case "$one" in /*) ;; *) one="$_KSANA_REPO_ROOT/$one" ;; esac
        one=$(cd -- "$one" 2>/dev/null && pwd) || continue
        [ "$one" = "/" ] && continue
        printf '%s\n' "$one"
      done
    } 2>/dev/null | sort -u > "$_reg_tmp" 2>/dev/null
    if cmp -s "$_reg_tmp" "$reg" 2>/dev/null; then
      rm -f "$_reg_tmp"
    else
      mv -f "$_reg_tmp" "$reg" 2>/dev/null || rm -f "$_reg_tmp"
    fi

    local marker="# Generated by tools/sccache_env.sh"
    if [ -f "$default_conf" ] && ! head -1 "$default_conf" 2>/dev/null | grep -qF "$marker"; then
      echo "[WARN] $default_conf 不是本脚本生成的，未覆盖。" >&2
      echo "       若 sccache server 被自动拉起后命中率变 0，重跑 tools/sccache_env.sh init。" >&2
    elif [ -s "$reg" ]; then
      local union_toml="" root esc2
      while IFS= read -r root; do
        [ -n "$root" ] || continue
        esc2=${root//\\/\\\\}
        esc2=${esc2//\"/\\\"}
        if [ -z "$union_toml" ]; then union_toml="\"$esc2\""; else union_toml="$union_toml, \"$esc2\""; fi
      done < "$reg"
      if [ -n "$union_toml" ]; then
        mkdir -p "$(dirname -- "$default_conf")" 2>/dev/null || true
        local dtmp="${default_conf}.tmp.$$"
        {
          cat <<EOF
$marker — fallback for auto-started sccache servers.
# Every checkout that ran "tools/sccache_env.sh init" is listed here as a base
# directory, so a server started without SCCACHE_CONF still normalizes paths.
# The backends are here too, so a server started in a shell that never sourced
# anything still uses the shared Redis and the configured L0 instead of
# sccache's defaults. Regenerated on each init; do not edit by hand.
basedirs = [$union_toml]
EOF
          _ksana_conf_backends
        } > "$dtmp"
        if cmp -s "$dtmp" "$default_conf" 2>/dev/null; then
          rm -f "$dtmp"
        else
          mv -f "$dtmp" "$default_conf" 2>/dev/null || rm -f "$dtmp"
        fi
      fi
    fi
  fi

  export SCCACHE_CONF="$conf"
  export KSANA_SCCACHE_BASEDIR="$dirs"

  # 内容变了才重启 server；内容没变就完全不动它，重复执行无副作用。
  local want stamp
  want=$(md5sum "$conf" 2>/dev/null | cut -d' ' -f1)
  stamp="$SCCACHE_DIR/.ksana_conf_md5"
  if [ "$(cat "$stamp" 2>/dev/null)" != "$want" ]; then
    if command -v sccache >/dev/null 2>&1; then
      sccache --stop-server >/dev/null 2>&1 || true
      echo "$want" > "$stamp" 2>/dev/null || true
      _ksana_conf_restarted=1
    fi
  fi
  return 0
}


# ---------------------------------------------------------------------------
# 2. 子命令
# ---------------------------------------------------------------------------
_ksana_doctor() {
  local rc=0
  echo "== 二进制 =="
  if command -v sccache >/dev/null 2>&1; then
    echo "  sccache: $(command -v sccache) $(sccache --version 2>/dev/null | head -1)"
  else
    echo "  [FAIL] 找不到 sccache"; rc=1
  fi
  if command -v ninja >/dev/null 2>&1; then
    echo "  ninja:   $(command -v ninja)"
  else
    echo "  [WARN] 找不到 ninja（cmake -G Ninja 需要它）"
  fi

  echo "== 环境 =="
  [ -n "${SCCACHE_REDIS_PASSWORD:-}" ] && echo "  SCCACHE_REDIS_PASSWORD: 已设置"
  if [ -n "${SCCACHE_REDIS_ENDPOINT:-}" ]; then
    echo "  SCCACHE_REDIS_ENDPOINT: $SCCACHE_REDIS_ENDPOINT"
  else
    echo "  [WARN] 未设置 SCCACHE_REDIS_ENDPOINT，只有本地 L0，无法跨机共享"
  fi
  echo "  SCCACHE_DIR:            $SCCACHE_DIR"
  echo "  SCCACHE_MULTILEVEL_CHAIN: $SCCACHE_MULTILEVEL_CHAIN"

  echo "== sccache 配置 =="
  if [ -n "${SCCACHE_CONF:-}" ]; then
    if [ -f "$SCCACHE_CONF" ]; then
      echo "  SCCACHE_CONF: $SCCACHE_CONF"
      sed -n 's/^basedirs *= */  basedirs = /p; s/^hash_working_directory *= */  hash_working_directory = /p' "$SCCACHE_CONF"
    else
      echo "  [FAIL] SCCACHE_CONF 指向的文件不存在: $SCCACHE_CONF"; rc=1
    fi
  else
    echo "  [WARN] 未设置 SCCACHE_CONF —— 用 cmake 配一次，它会打印生成的配置路径"
  fi

  echo "== 服务端实际生效的配置 =="
  # 只有 server 侧读到的 basedirs 才影响 key；client 侧查询显示 (none) 是正常的。
  local out
  out=$(SCCACHE_LOG=debug SCCACHE_NO_DAEMON=1 sccache --show-stats 2>&1 \
        | grep -m1 "Using basedirs" | sed 's/.*Using basedirs for path normalization: //')
  if [ -n "$out" ]; then
    echo "  basedirs: $out"
  else
    echo "  [FAIL] server 没有 basedirs，缓存 key 里仍带绝对路径"; rc=1
  fi

  echo "== 已知会破坏编译的环境变量 =="
  if [ -n "${LD_PRELOAD:-}" ]; then
    echo "  [WARN] LD_PRELOAD=$LD_PRELOAD"
    echo "         静态链接的 sccache 不受影响，但 conda 的 python/pip 会因 ssl 崩"
    echo "         （configure 阶段 CUTLASS 跑 pip install -e . 会失败）。"
    echo "         git/ld 反而依赖它（libldap 要 EVP_md2），所以别全局删，只给 python 去掉。"
  fi
  return $rc
}

# 幂等安装：已有就跳过，没有才装。反复执行无副作用。
# sccache 本体：优先用 pip（不依赖 root、版本新），失败再试包管理器。
# redis-cli：只用于 doctor 检查连通性，sccache 的 Redis 客户端是内建的，装不上也不影响缓存。
# 固定版本，跨机共享的前提之一：不同 sccache 版本的 key 算法可能不同，混用会让
# Redis 共享失效且很难看出来（各自看 stats 都正常）。要升级时改这里并在所有机器上
# 重跑 ensure，同时把 KSANA_TRITON_CACHE_VERSION 也加一。
# 固定版本。必须 >= 0.21.0：per-compile SCCACHE_BASEDIRS（mozilla/sccache#3065）
# 从 0.21 才有，没有它就只能让 server 在启动时读一次 basedirs，一个 MR 一个目录的
# 场景里第二个目录会全 miss。版本不一致还会让跨机 Redis 共享失效，且各自看 stats
# 都正常，很难排查。升级时改这里、所有机器重跑 ensure，并把
# KSANA_TRITON_CACHE_VERSION 也加一。
export KSANA_SCCACHE_VERSION="${KSANA_SCCACHE_VERSION:-0.21.0}"
_KSANA_SCCACHE_MIN="0.21.0"
# pip 源（含公司镜像）通常只到 0.16，所以指定版本时优先用官方 release 二进制。
_KSANA_SCCACHE_REL="https://github.com/mozilla/sccache/releases/download"
_KSANA_SCCACHE_ASSET="x86_64-unknown-linux-musl"

# 固定装到 /usr/local/bin：所有机器位置一致，不用配 PATH，也不用猜。
# 不可写（非 root）时才回退到缓存目录并把它前置到 PATH。
export KSANA_SCCACHE_BIN_DIR="${KSANA_SCCACHE_BIN_DIR:-/usr/local/bin}"
if [ ! -w "$KSANA_SCCACHE_BIN_DIR" ] 2>/dev/null; then
  export KSANA_SCCACHE_BIN_DIR="$KSANA_CACHE_ROOT/bin"
fi

# 输出当前安装的 sccache 版本号，没有则空
_ksana_sccache_ver() {
  command -v sccache >/dev/null 2>&1 || return 0
  sccache --version 2>/dev/null | awk 'NR==1{for(i=1;i<=NF;i++) if($i ~ /^[0-9]+\.[0-9]+/) {print $i; exit}}'
}

# 版本比较：$1 < $2 返回 0
_ksana_ver_lt() {
  [ "$1" = "$2" ] && return 1
  [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -1)" = "$1" ]
}

# 从官方 release 下载并校验，装到 $KSANA_SCCACHE_BIN_DIR。失败返回非 0。
_ksana_install_official() {
  local ver=$1
  # 记下安装前生效的那份：若它事后消失（典型是被 pip 从 conda env 卸掉），
  # 调用者的 shell 很可能还把它缓存在 hash 表里，装完要提示 hash -r。
  local _ksana_prev_sccache; _ksana_prev_sccache=$(command -v sccache 2>/dev/null || true)
  local url="${_KSANA_SCCACHE_REL}/v${ver}/sccache-v${ver}-${_KSANA_SCCACHE_ASSET}.tar.gz"
  local tmpd; tmpd=$(mktemp -d "${TMPDIR:-/tmp}/sccache.XXXXXX") || return 1
  echo "  下载 $url"
  if ! curl -fsSL --retry 3 --connect-timeout 20 -o "$tmpd/p.tgz" "$url"; then
    rm -rf "$tmpd"; return 1
  fi
  if curl -fsSL --connect-timeout 20 -o "$tmpd/p.sha" "${url}.sha256" 2>/dev/null; then
    local want got
    want=$(tr -d '[:space:]' < "$tmpd/p.sha" | cut -c1-64)
    got=$(sha256sum "$tmpd/p.tgz" | cut -d' ' -f1)
    if [ -n "$want" ] && [ "$want" != "$got" ]; then
      echo "  [FAIL] sha256 不匹配（期望 $want，实际 $got）" >&2
      rm -rf "$tmpd"; return 1
    fi
    [ -n "$want" ] && echo "  sha256 校验通过"
  else
    echo "  [WARN] 取不到官方 sha256，继续（建议人工核对）" >&2
  fi
  if ! tar -xzf "$tmpd/p.tgz" -C "$tmpd" 2>/dev/null; then
    rm -rf "$tmpd"; return 1
  fi
  local bin; bin=$(find "$tmpd" -type f -name sccache -perm -u+x 2>/dev/null | head -1)
  [ -n "$bin" ] || { rm -rf "$tmpd"; return 1; }
  mkdir -p "$KSANA_SCCACHE_BIN_DIR" 2>/dev/null || { rm -rf "$tmpd"; return 1; }
  local dest="$KSANA_SCCACHE_BIN_DIR/sccache"
  if ! install -m 0755 "$bin" "$dest" 2>/dev/null; then
    rm -rf "$tmpd"; return 1
  fi
  rm -rf "$tmpd"
  case ":${PATH}:" in
    *":$KSANA_SCCACHE_BIN_DIR:"*) ;;
    *) export PATH="$KSANA_SCCACHE_BIN_DIR:$PATH" ;;
  esac
  # 只影响本脚本这个 shell。调用者的交互 shell 仍可能把 sccache 的路径缓存在
  # hash 表里（典型：原来那份在 conda env 下，被 pip 卸载后路径已不存在，
  # 于是报 "No such file or directory"）。所以下面要提示一句。
  hash -r 2>/dev/null || true
  echo "  已安装 $dest ($("$dest" --version 2>/dev/null | head -1))"
  if [ -n "${_ksana_prev_sccache:-}" ] && [ "$_ksana_prev_sccache" != "$dest" ] \
     && [ ! -e "$_ksana_prev_sccache" ]; then
    echo "  注意：旧的 $_ksana_prev_sccache 已不存在。当前 shell 可能还缓存着它的路径，"
    echo "        执行 hash -r（或新开一个 shell）再用 sccache。"
  fi
  return 0
}

_ksana_ensure() {
  local changed=0
  local want="$KSANA_SCCACHE_VERSION"
  local have; have=$(_ksana_sccache_ver)

  # 幂等前提：如果 $KSANA_SCCACHE_BIN_DIR 下已经有期望版本，直接前置到 PATH，
  # 不要因为 shell 的 PATH 还没更新（新开的 shell、env -i 等）就重新下载。
  if [ -n "$want" ] && [ -x "$KSANA_SCCACHE_BIN_DIR/sccache" ]; then
    local pinned; pinned=$("$KSANA_SCCACHE_BIN_DIR/sccache" --version 2>/dev/null \
      | awk 'NR==1{for(i=1;i<=NF;i++) if($i ~ /^[0-9]+\.[0-9]+/) {print $i; exit}}')
    if [ "$pinned" = "$want" ]; then
      case ":${PATH}:" in
        *":$KSANA_SCCACHE_BIN_DIR:"*) ;;
        *) export PATH="$KSANA_SCCACHE_BIN_DIR:$PATH" ;;
      esac
      hash -r 2>/dev/null || true
      have=$(_ksana_sccache_ver)
    fi
  fi

  if [ -n "$have" ] && { [ -z "$want" ] || [ "$have" = "$want" ]; }; then
    echo "sccache: 已安装 $have ($(command -v sccache))"
  else
    if [ -n "$have" ]; then
      echo "sccache: 版本 $have != 期望 ${want:-任意}，安装指定版本 ..."
    else
      echo "sccache: 未安装（期望 ${want:-任意}），尝试安装 ..."
    fi
    # 指定版本时先走官方二进制：pip/发行版仓库多半拿不到 0.21+。
    if [ -n "$want" ] && _ksana_install_official "$want"; then
      :
    else
      local pkg="sccache"
      [ -n "$want" ] && pkg="sccache==${want}"
      if command -v pip >/dev/null 2>&1 && pip install --quiet "$pkg" 2>/dev/null; then
        :
      elif command -v pip3 >/dev/null 2>&1 && pip3 install --quiet "$pkg" 2>/dev/null; then
        :
      elif command -v cargo >/dev/null 2>&1 && [ -n "$want" ]; then
        cargo install --quiet sccache --version "$want" --locked 2>/dev/null || true
      elif command -v apt-get >/dev/null 2>&1; then
        sudo apt-get install -y sccache 2>/dev/null || true
      elif command -v dnf >/dev/null 2>&1; then
        sudo dnf install -y sccache 2>/dev/null || true
      elif command -v yum >/dev/null 2>&1; then
        sudo yum install -y sccache 2>/dev/null || true
      fi
    fi
    have=$(_ksana_sccache_ver)
    if [ -z "$have" ]; then
      echo "sccache: [FAIL] 自动安装失败，请手动安装后重试" >&2
      echo "         参考 https://github.com/mozilla/sccache#installation" >&2
      return 1
    fi
    if [ -n "$want" ] && [ "$have" != "$want" ]; then
      echo "sccache: [FAIL] 装到的是 $have，期望 $want。" >&2
      echo "         指定版本请用官方二进制（需能访问 github.com），或手动放置到 $KSANA_SCCACHE_BIN_DIR/sccache" >&2
      echo "         或设 KSANA_SCCACHE_VERSION= 接受当前版本（但所有机器要一致）。" >&2
      return 1
    fi
    if _ksana_ver_lt "$have" "$_KSANA_SCCACHE_MIN"; then
      echo "sccache: [WARN] $have < $_KSANA_SCCACHE_MIN，不支持 per-compile basedirs，" >&2
      echo "         第二个 checkout 会全 miss。请装 $_KSANA_SCCACHE_MIN 或更高版本。" >&2
    fi
    echo "sccache: 安装成功 $have"
    changed=1
  fi

  if command -v redis-cli >/dev/null 2>&1; then
    echo "redis-cli: 已安装 ($(command -v redis-cli))"
  else
    echo "redis-cli: 未安装（仅 doctor 的连通性检查需要，不影响 sccache 本身）"
    if command -v apt-get >/dev/null 2>&1; then
      sudo apt-get install -y redis-tools 2>/dev/null || true
    elif command -v dnf >/dev/null 2>&1; then
      sudo dnf install -y redis 2>/dev/null || true
    elif command -v yum >/dev/null 2>&1; then
      sudo yum install -y redis 2>/dev/null || true
    fi
    if command -v redis-cli >/dev/null 2>&1; then
      echo "redis-cli: 安装成功"
    else
      echo "redis-cli: 跳过（可选组件）"
    fi
  fi

  if ! command -v ninja >/dev/null 2>&1; then
    echo "ninja: 未安装，尝试安装 ..."
    if command -v pip >/dev/null 2>&1 && pip install --quiet ninja 2>/dev/null; then
      :
    elif command -v apt-get >/dev/null 2>&1; then
      sudo apt-get install -y ninja-build 2>/dev/null || true
    elif command -v dnf >/dev/null 2>&1; then
      sudo dnf install -y ninja-build 2>/dev/null || true
    fi
    command -v ninja >/dev/null 2>&1 && echo "ninja: 安装成功"
  fi

  echo
  if [ "$changed" = 1 ]; then
    echo "有组件刚安装，重新执行本命令（或 tools/build.sh）继续。"
  else
    echo "全部就绪，无需安装。"
  fi
  return 0
}

# ---------------------------------------------------------------------------
# 一键编译：环境 → configure → sccache server → 编译 → 命中率
# ---------------------------------------------------------------------------
_ksana_build_usage() {
  sed -n '/^_ksana_build_usage() {/,/^}/p' "${BASH_SOURCE[0]}" >/dev/null 2>&1
  cat <<'USAGE'
用法: tools/sccache_env.sh build [选项] [-- ninja 额外参数...]

  -B <dir>        build 目录，默认 <repo>/build
  -j <n>          并行度，默认 min(核数, 96)
  -t <target>      ninja 目标，默认 torch_serving；-t all 表示全部
  -s <sm>          算力，如 90 / 90a / 80,86,89；省略则自动探测（多花 42s）
  --clean          先 ninja -t clean 再编（sccache 仍有效）
  --fresh          删掉 build 目录重新 configure
  --no-sccache     本次关闭 sccache，直接编译
  -n               只打印命令，不执行
  -h               本帮助

额外 cmake 参数用环境变量 KSANA_CMAKE_ARGS 传入。
USAGE
}

_ksana_build() {
  shift  # 去掉 "build" 本身
  local bld="$_KSANA_REPO_ROOT/build"
  local jobs target=torch_serving sm="" do_clean=0 do_fresh=0 dry=0 no_sccache=0
  local extra=() cores
  cores=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 32)
  # 默认按核数并行，但不超过 96：实测 384 核机器上 -j96 已跑满内存带宽，
  # 再高只增加链接期的内存压力。
  jobs=$(( cores > 96 ? 96 : cores ))

  while [ $# -gt 0 ]; do
    case "$1" in
      -B)           bld=$2; shift 2 ;;
      -j)           jobs=$2; shift 2 ;;
      -t|--target)  target=$2; shift 2 ;;
      -s|--sm)      sm=$2; shift 2 ;;
      --clean)      do_clean=1; shift ;;
      --fresh)      do_fresh=1; shift ;;
      --no-sccache) no_sccache=1; shift ;;
      -n|--dry-run) dry=1; shift ;;
      -h|--help)    _ksana_build_usage; return 0 ;;
      --)           shift; extra=("$@"); break ;;
      *)            echo "错误: 未知参数 '$1'（-h 看用法）" >&2; return 2 ;;
    esac
  done

  case "$bld" in /*) ;; *) bld="$_KSANA_REPO_ROOT/$bld" ;; esac
  [ "$target" = all ] && target=""

  _kb_note() { echo "== $*"; }
  _kb_run() { if [ "$dry" = 1 ]; then echo "  + $*"; else "$@"; fi; }
  _kb_die() { echo "错误: $*" >&2; return 1; }

  [ "$no_sccache" = 1 ] && export KSANA_USE_SCCACHE=OFF
  [ "$do_fresh" = 1 ] && { _kb_note "删除 build 目录 $bld"; _kb_run rm -rf "$bld"; }

  # ---- configure ----------------------------------------------------------
  if [ ! -f "$bld/build.ninja" ]; then
    _kb_note "configure → $bld"
    # build 目录名参与缓存 key（-ffile-prefix-map 会被归一化成目录名）。
    # 换成一个新名字，C/C++ 会全部 miss，所以提示一下。
    local mark="$SCCACHE_DIR/.ksana_build_dirname" cur prev
    cur=$(basename "$bld")
    prev=$(cat "$mark" 2>/dev/null || true)
    if [ -n "$prev" ] && [ "$prev" != "$cur" ]; then
      echo "注意: build 目录名从 '$prev' 变成 '$cur'。" >&2
      echo "      目录名进缓存 key，C/C++ 会全部 miss；想复用缓存请沿用原名。" >&2
    fi
    [ "$dry" = 1 ] || echo "$cur" > "$mark" 2>/dev/null || true

    local cfg=(-S "$_KSANA_REPO_ROOT" -B "$bld" -G Ninja
               -DCMAKE_BUILD_TYPE=Release)
    [ -n "$sm" ] && cfg+=(-DSM="$sm")
    if [ -n "${KSANA_CMAKE_ARGS:-}" ]; then
      # shellcheck disable=SC2206
      cfg+=(${KSANA_CMAKE_ARGS})
    fi

    # configure 会调 conda 的 python 跑 pip（CUTLASS 的 kernel 生成器）。若进程里
    # 有指向旧 openssl 的 LD_PRELOAD，python 的 ssl 会加载失败，报
    #   "Can't connect to HTTPS URL because the SSL module is not available"
    # 而 git 的 libldap 反过来依赖它（要 EVP_md2），所以不能全局删——只对本次
    # configure 去掉。要保留就设置 KSANA_KEEP_LD_PRELOAD=1。
    if [ -n "${LD_PRELOAD:-}" ] && [ "${KSANA_KEEP_LD_PRELOAD:-0}" != 1 ]; then
      echo "注意: configure 期间临时去掉 LD_PRELOAD（python ssl 会被它破坏）：" >&2
      echo "      $LD_PRELOAD" >&2
      echo "      若 git 拉取因此失败，设 KSANA_KEEP_LD_PRELOAD=1 保留。" >&2
      unset LD_PRELOAD
    fi

    local t0; t0=$(date +%s)
    _kb_run cmake "${cfg[@]}" || _kb_die "configure 失败，日志见 $bld/CMakeFiles/CMakeOutput.log"
    _kb_note "configure 完成 $(( $(date +%s) - t0 ))s"
  else
    _kb_note "复用已有 build 目录 $bld（重新配置用 --fresh）"
  fi

  # ---- 让 server 读到这个 checkout 的 basedirs -----------------------------
  # 配置由脚本自己写（和手动 cmake 用同一份），不再依赖 cmake 生成后手动 source。
  if [ "$no_sccache" != 1 ]; then
    if [ "$dry" = 1 ]; then
      echo "  + 写入 $KSANA_CACHE_ROOT/conf 并（必要时）重启 sccache server"
    else
      _ksana_conf_restarted=0
      _ksana_write_conf || _kb_die "写 sccache 配置失败"
      [ "${_ksana_conf_restarted:-0}" = 1 ] && _kb_note "sccache 配置已更新，server 会按新 basedirs 重启"
    fi
    _kb_run sccache --zero-stats >/dev/null 2>&1 || true
  fi

  # ---- 编译 ---------------------------------------------------------------
  if [ "$do_clean" = 1 ]; then
    _kb_note "清理对象文件（保留 sccache）"
    _kb_run ninja -C "$bld" -t clean $target || _kb_die "ninja -t clean 失败"
  fi

  _kb_note "编译 ${target:-全部} -j$jobs"
  local b0; b0=$(date +%s)
  _kb_run ninja -C "$bld" -j"$jobs" $target ${extra[@]+"${extra[@]}"} || _kb_die "编译失败"
  [ "$dry" = 1 ] && return 0
  _kb_note "编译完成 $(( $(date +%s) - b0 ))s"

  [ "$no_sccache" != 1 ] && _ksana_stats
  return 0
}

_ksana_stats() {
  # --zero: 把计数器归零后退出。sccache 的计数器是累计的（server 启动以来），
  # 想看单次构建就得在构建前归零；build 子命令会自动做这一步，手写 ninja 则要
  # 自己调用。
  case "${1:-}" in
    -z|--zero)
      sccache --zero-stats >/dev/null 2>&1 || true
      echo "计数器已归零；下一次构建的 stats 就是这一次的。"
      return 0
      ;;
  esac

  local out
  out=$(sccache --show-stats 2>&1)
  echo "== 自上次归零以来（累计；单次构建请先 stats --zero） =="
  echo "$out" | grep -E '^(Compile requests|Cache hits|Cache misses|Cache hits rate|Compilation failures)'
  echo "-- 分层 --"
  echo "$out" | grep -E 'L[0-9] \(' || true

  # 计数器属于 server 进程：server 退出（默认空闲 10 分钟，SCCACHE_IDLE_TIMEOUT）
  # 或被重启后就归零，但缓存条目还在磁盘/Redis 里。光看 0 会误判成「统计失效」，
  # 所以这里把缓存实况一并报出来，并说明这不是故障。
  local reqs entries size
  reqs=$(echo "$out" | awk '/^Compile requests +[0-9]/{print $NF}')
  entries=$(find "${SCCACHE_DIR:-/nonexistent}" -type f 2>/dev/null | wc -l)
  size=$(du -sh "${SCCACHE_DIR:-/nonexistent}" 2>/dev/null | cut -f1)
  if [ "${reqs:-0}" = "0" ] && [ "${entries:-0}" -gt 0 ]; then
    echo
    echo "注意：上面的 0 不代表缓存失效。"
    echo "      sccache 的计数器跟着 server 进程走，server 退出（默认空闲 10 分钟，"
    echo "      或重启、重跑 init）之后就归零。"
    echo "      本地缓存仍然完好：${entries} 个条目、${size}（${SCCACHE_DIR}）。"
    echo "      随便编一次目标，命中会立刻重新计数。"
  fi

  # 累计值很容易被误读成「这次构建的命中率」——多跑几次热构建会把冷编译的
  # miss 稀释掉。这里明确给出获取单次数据的办法。
  echo
  echo "想看单次构建：构建前跑 tools/sccache_env.sh stats --zero；"
  echo "或用 tools/sccache_env.sh build（它会自己先归零）。"
}

_ksana_clean_local() {
  sccache --stop-server >/dev/null 2>&1 || true
  rm -rf "$SCCACHE_DIR"
  mkdir -p "$SCCACHE_DIR"
  echo "已清空本地 L0: $SCCACHE_DIR（共享 Redis 未动）"
  echo "注意：L0 清空后首次编译会回落到 L1，命中率仍需 server 启动后自行观察。"
}

# 一次性初始化：装组件 → 写配置 → 让 server 读新配置。
# 之后手写 cmake / ninja 即可，不需要再 source 任何东西。
_ksana_init() {
  echo "== 1/3 检查并安装组件"
  _ksana_ensure || return 1
  if ! command -v sccache >/dev/null 2>&1; then
    echo "sccache 不可用，无法继续" >&2
    return 1
  fi

  echo
  echo "== 2/3 写 sccache 配置"
  _ksana_conf_restarted=0
  _ksana_write_conf || return 1
  echo "  SCCACHE_CONF = $SCCACHE_CONF"
  echo "  basedirs     = [$KSANA_SCCACHE_BASEDIR]"

  echo
  echo "== 3/3 起 server 并确认它读到了 basedirs"
  sccache --start-server >/dev/null 2>&1 || true
  local out
  out=$(SCCACHE_LOG=debug SCCACHE_NO_DAEMON=1 sccache --show-stats 2>&1 \
        | grep -m1 "Using basedirs" | sed 's/.*normalization: //')
  if [ -n "$out" ]; then
    echo "  server basedirs: $out"
  else
    echo "  [FAIL] server 没读到 basedirs" >&2
    return 1
  fi

  echo
  echo "就绪。缓存根目录：$KSANA_CACHE_ROOT"
  echo "  L0 磁盘 $SCCACHE_DIR ($SCCACHE_CACHE_SIZE)"
  echo "  L1 Redis ${SCCACHE_REDIS_ENDPOINT:-<未设置，只有本机缓存>}"
  if [ -z "${SCCACHE_REDIS_ENDPOINT:-}" ]; then
    # 共享缓存没开=换机器/换用户拿不到任何产物，而命中率看起来仍然正常，
    # 很容易一直用下去才发现。这里必须显眼。
    echo
    echo "  [WARN] 没有配置共享 Redis，本机之外都命中不了（换机器、换用户、CI 都是 0）。"
    echo "         写进 ~/.config/KsanaLLM/sccache.env（或 /etc/KsanaLLM/sccache.env）："
    echo "           export SCCACHE_REDIS_ENDPOINT=redis://<host>:<port>"
    echo "           export SCCACHE_REDIS_PASSWORD='<password>'"
    echo "         然后重跑 tools/sccache_env.sh init。"
  fi
  echo "  deps   ${KSANA_DEPS_DIR:-$KSANA_CACHE_ROOT/deps[<生成器后缀>]}（cmake 按生成器推导）"
  echo "  triton ${KSANA_TRITON_KERNEL_PATH:-$KSANA_CACHE_ROOT/triton/sm<SM>}（cmake 按 SM 推导）"
  echo
  echo "接下来直接手写 cmake 即可，例如："
  echo "  cmake -S $_KSANA_REPO_ROOT -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSM=90"
  echo "  cmake --build build -j96"
  echo
  echo "依赖目录按生成器自动分开（deps / deps-ninja …），所以 -G Ninja 和 make 可以并存，"
  echo "各自一套依赖、互不冲突。想强制共用一份就 export KSANA_DEPS_DIR=<目录>。"
  echo
  echo "注意：脚本里 export 的变量只对 source 过的 shell 有效；server 已经按上面的"
  echo "配置起来了，所以别的 shell 里编译同样命中。server 被重启后需要重新跑一次本命令。"
  return 0
}

# ---------------------------------------------------------------------------
# 3. 主流程
# ---------------------------------------------------------------------------
case "${1:-}" in
  build)       _ksana_build "$@"; exit $? ;;
  init)        _ksana_init; exit $? ;;
  ensure)      _ksana_ensure; exit $? ;;
  doctor)      _ksana_doctor; exit $? ;;
  stats)       _ksana_stats "${2:-}"; exit $? ;;
  clean-local) _ksana_clean_local; exit 0 ;;
esac

[ -n "${_ksana_warn:-}" ] && echo "警告: $_ksana_warn" >&2

# 变量导出了不等于能用：没装 sccache 时必须说清楚，否则会以为已经生效。
# 这里不自动安装（source 一个脚本不该往系统里装东西），只提示 ensure。
_ksana_ready=1
if ! command -v sccache >/dev/null 2>&1; then
  _ksana_ready=0
  echo "[FAIL] 找不到 sccache 命令，缓存不会生效（编译仍可正常进行，只是不走缓存）。" >&2
  echo "       安装：tools/sccache_env.sh ensure   然后重新 source 本脚本" >&2
fi
if [ -z "${SCCACHE_REDIS_ENDPOINT:-}" ]; then
  echo "[WARN] 未设置 SCCACHE_REDIS_ENDPOINT，只有本地 L0，无法跨机共享。" >&2
  echo "       写进 ~/.config/KsanaLLM/sccache.env：export SCCACHE_REDIS_ENDPOINT=redis://<host>:<port>" >&2
fi

# 默认布局下 KSANA_TRITON_KERNEL_PATH 在 $HOME 里，它会被烘焙进
# -DTRITON_KERNEL_PATH="<绝对路径>"，落在 basedir 之外、sccache 无法归一化。
# 只要所有机器的 $HOME 相同，字面值就相同，跨机照常命中（实测 C/C++ 99.8%）。
# $HOME 不同的环境必须用 KSANA_CACHE_ROOT 指到公共路径。

if [ "$_ksana_ready" = 1 ]; then
  # 直接写好配置并导出 SCCACHE_CONF，手写 cmake 就不用再 source 生成的脚本了。
  _ksana_conf_restarted=0
  _ksana_write_conf >/dev/null 2>&1 || true
fi

if [ "$_ksana_ready" = 1 ]; then
  echo "sccache 环境已就绪："
else
  echo "环境变量已导出，但 sccache 不可用（见上面的 FAIL）："
fi
echo "  SCCACHE_DIR=$SCCACHE_DIR  (chain=$SCCACHE_MULTILEVEL_CHAIN)"
[ -n "${SCCACHE_REDIS_ENDPOINT:-}" ] && echo "  L1=$SCCACHE_REDIS_ENDPOINT"
[ -n "${SCCACHE_CONF:-}" ] && echo "  SCCACHE_CONF=$SCCACHE_CONF"
echo
echo "路径配置（都有默认值，路径类一般不用改）："
echo "  KSANA_CACHE_ROOT         = ${KSANA_CACHE_ROOT}"
echo "  KSANA_SCCACHE_BASEDIR    = ${KSANA_SCCACHE_BASEDIR:-<未设置：取 source 根目录>}"
echo "  Triton 产物目录          = ${KSANA_TRITON_KERNEL_PATH:-$KSANA_CACHE_ROOT/triton/sm<SM>/triton_kernel_files（cmake 按 SM 推导）}"
echo "  KSANA_DEPS_DIR           = ${KSANA_DEPS_DIR:-$KSANA_CACHE_ROOT/deps[<生成器后缀>]（cmake 按生成器推导）}"
echo
echo "接下来直接手写 cmake 即可（本 shell 已带好配置）："
echo "  cmake -S $_KSANA_REPO_ROOT -B <build> -G Ninja -DCMAKE_BUILD_TYPE=Release -DSM=<本机算力，如 90>"
echo "  cmake --build <build> -j96"
echo
echo "  通常只需要配 SCCACHE_REDIS_ENDPOINT / SCCACHE_REDIS_PASSWORD，其余都有默认值。"
echo "  -DSM 跳过 GPU 探测：那条 python 脚本要 42s（ctypes 初始化 CUDA 并枚举所有卡）。"
echo "  这些环境变量只在首次 configure 时写入 CMakeCache；之后修改要删 cache 或显式 -D。"

if [ "$_ksana_ready" = 0 ]; then
  return 1 2>/dev/null || exit 1
fi
