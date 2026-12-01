#!/usr/bin/env bash
set -uo pipefail

# 可执行文件所在目录
INPUT_DIR="./ex2"

INPUT_DIR="$(cd "$INPUT_DIR" && pwd)" || exit 1
OUT_DIR="$INPUT_DIR/acu_reports"
mkdir -p "$OUT_DIR" || exit 1

# 让程序在其所在目录运行
cd "$INPUT_DIR" || exit 1

for bin in "$INPUT_DIR"/*; do
    # 只处理当前目录下可执行的 ELF 文件，跳过脚本和子目录
    [[ -f "$bin" && -x "$bin" ]] || continue
    [[ "$(file -b -- "$bin")" == *ELF* ]] || continue

    name="$(basename "$bin")"
    echo "开始采集：$name"

    if acu \
        --profile-from-start on \
        --set=full \
        --target-processes all \
        -o "$OUT_DIR/$name" \
        -f \
        "$bin"; then
        echo "采集成功：$name"
    else
        echo "采集失败：$name，继续下一个" >&2
    fi
done

echo "报告目录：$OUT_DIR"