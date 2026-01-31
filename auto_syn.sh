#!/bin/bash

# ANSI color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# --- 1. 检查输入参数 ---
# 这个检查需要提前，因为我们需要BLOCK_NUM来命名日志文件
if [ $# -ne 1 ]; then
    echo -e "${RED}Usage: $0 <block_number>${NC}"
    echo -e "${BLUE}Example: $0 5${NC}"
    exit 1
fi

BLOCK_NUM=$1

# --- 2. 设置日志和目录 ---
# 当前脚本所在目录（作为工作根目录）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/sync_log"
mkdir -p "$LOG_DIR"

# 使用 BLOCK_NUM 来为日志和表格文件添加后缀
LOG_FILE="$LOG_DIR/synthesis_${BLOCK_NUM}.log"
TABLE_FILE="$LOG_DIR/progress_table_${BLOCK_NUM}.csv"

# 将所有后续输出（stdout和stderr）重定向到终端和新的日志文件
exec > >(tee -a "$LOG_FILE") 2>&1

# 在日志顶部添加时间戳
echo "========================================================================"
echo "Script started for Block ${BLOCK_NUM} at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Log file: $LOG_FILE"
echo "Progress table: $TABLE_FILE"
echo "========================================================================"
echo

# --- 3. 模块列表和报告目录设置 ---
MODULES=("vitdet_top") # For testing

REPORT_ROOT="$SCRIPT_DIR/report"

# 可选：source Xilinx 环境（根据你的安装路径调整）
# source /tools/Xilinx/Vitis_HLS/2022.2/settings64.sh

# --- 4. 初始化进度表 ---
echo "Initializing progress table: $TABLE_FILE"
echo "Module,Status,Time Taken" > "$TABLE_FILE"
for TOP in "${MODULES[@]}"; do
    echo "$TOP,Pending,-" >> "$TABLE_FILE"
done
echo

# --- 5. 主循环，处理每个模块 ---
total_start_time=$(date +%s)
module_count=0
total_modules=${#MODULES[@]}

for TOP in "${MODULES[@]}"; do
    ((module_count++))
    echo "========================================================================"
    echo -e "${BLUE}Processing module ${GREEN}$module_count/$total_modules: $TOP${BLUE} (Block $BLOCK_NUM)${NC}"
    echo "========================================================================"

    # 更新进度表状态为 "In Progress"
    sed -i "s/^$TOP,Pending,-/$TOP,In Progress,-/" "$TABLE_FILE"

    MODULE_REPORT_DIR="$REPORT_ROOT/$TOP"
    mkdir -p "$MODULE_REPORT_DIR"

    PROJECT_DIR="$SCRIPT_DIR/vitdet"
    SOLUTION_DIR="$PROJECT_DIR/solution1"

    if [ -d "$PROJECT_DIR" ]; then
        rm -rf "$PROJECT_DIR"
    fi
    mkdir -p "$SOLUTION_DIR"

    TCL_SCRIPT="$SOLUTION_DIR/script_mine.tcl"
    
    # ==================== MODIFICATION START: Update TCL script ====================
    # 在TCL脚本中加入 export_design 命令
    cat > "$TCL_SCRIPT" <<EOF
open_project vitdet
set_top $TOP
add_files src/dynamic_vit.cpp
open_solution "solution1" -flow_target vivado
set_part {xcu250-figd2104-2L-e}
create_clock -period 3 -name default
csynth_design
export_design -rtl verilog -format ip_catalog
exit
EOF
    # ==================== MODIFICATION END ======================

    echo -e "${BLUE}Generated TCL script: ${GREEN}$TCL_SCRIPT${NC}"

    # 开始计时
    module_start_time=$(date +%s)
    
    echo -e "${BLUE}Running vitis_hls for Synthesis and IP Export...${NC}"
    if ! vitis_hls -f "$TCL_SCRIPT"; then
        module_end_time=$(date +%s)
        duration=$((module_end_time - module_start_time))
        minutes=$((duration / 60))
        seconds=$((duration % 60))
        time_str="${minutes}m ${seconds}s"

        echo -e "${RED}ERROR: vitis_hls failed for module $TOP after $time_str${NC}"
        # 更新进度表状态为 "Failed"
        sed -i "s/^$TOP,In Progress,-/$TOP,Failed,$time_str/" "$TABLE_FILE"
        continue
    fi
    
    # 结束计时
    module_end_time=$(date +%s)
    duration=$((module_end_time - module_start_time))
    minutes=$((duration / 60))
    seconds=$((duration % 60))
    time_str="${minutes}m ${seconds}s"
    
    echo -e "${GREEN}Module $TOP synthesis and export took: $time_str${NC}"

    # --- 处理报告文件 ---
    REPORT_SRC="$SOLUTION_DIR/syn/report/csynth.rpt"
    if [ -f "$REPORT_SRC" ]; then
        REPORT_DST="$MODULE_REPORT_DIR/blk${BLOCK_NUM}.rpt"
        cp "$REPORT_SRC" "$REPORT_DST"
        echo -e "${GREEN}✅ Copied report to: $REPORT_DST${NC}"
        # 更新进度表状态为 "Completed"
        sed -i "s/^$TOP,In Progress,-/$TOP,Completed,$time_str/" "$TABLE_FILE"
    else
        echo -e "${YELLOW}⚠️ WARNING: Report not found at $REPORT_SRC${NC}"
        # 更新进度表状态为 "No Report"
        sed -i "s/^$TOP,In Progress,-/$TOP,Completed (No Report),$time_str/" "$TABLE_FILE"
    fi

    # ==================== MODIFICATION START: Handle IP package ====================
    # --- 处理导出的IP包 ---
    IP_SRC="$SOLUTION_DIR/impl/export.zip"
    if [ -f "$IP_SRC" ]; then
        IP_DST="$MODULE_REPORT_DIR/blk${BLOCK_NUM}_ip.zip"
        mv "$IP_SRC" "$IP_DST"
        echo -e "${GREEN}📦 Moved IP package to: $IP_DST${NC}"
    else
        echo -e "${YELLOW}⚠️ WARNING: IP package not found at $IP_SRC${NC}"
    fi
    # ==================== MODIFICATION END ======================

    echo -e "${GREEN}✅ Finished module: $TOP${NC}"
    echo
done

# --- 6. 脚本结束，计算总耗时 ---
total_end_time=$(date +%s)
total_duration=$((total_end_time - total_start_time))
total_minutes=$((total_duration / 60))
total_seconds=$((total_duration % 60))

echo "========================================================================"
echo -e "${GREEN}🎉 All modules processed for block $BLOCK_NUM.${NC}"
echo -e "${BLUE}Total script execution time: ${total_minutes}m ${total_seconds}s${NC}"
echo "========================================================================"