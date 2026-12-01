import os
import re
import csv
import itertools
import argparse
import datetime
import subprocess
import shutil

# ===========================================================================
# 数据类型排序定义
# ===========================================================================
# 这里的顺序决定了 CSV 中 Input_Type 的排列顺序
# 逻辑：先布尔，再整型(由小到大)，再浮点(由小到大)，最后向量
TYPE_ORDER_LIST = [
    # Predicate
    'pred',
    # Integers (8-bit -> 64-bit)
    'b8', 'u8', 's8',
    'b16', 'u16', 's16',
    'b32', 'u32', 's32',
    'b64', 'u64', 's64',
    # Floats (16-bit -> 64-bit)
    'f16', 'bf16',
    'f32',
    'f64',
    # Vectors
    'u16x2', 's16x2',
    'f16x2', 'bf16x2', 'f32x2'
]

# 转换为字典以便快速查找索引，未在列表中的类型给一个默认大数值(999)
TYPE_SORT_MAP = {k: i for i, k in enumerate(TYPE_ORDER_LIST)}

# ---------------------------------------------------------------------------
# 0. 架构检测
# ---------------------------------------------------------------------------
DETECT_ARCH_CODE = r"""
#include <stdio.h>
#include <cuda_runtime.h>

int main() {
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    printf("GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("FP8 Support: %s\n", (prop.major >= 9) ? "Yes (Hopper+)" : "No");
    return 0;
}
"""

# ---------------------------------------------------------------------------
# 1. C++ 模板 (Updated for Mixed Precision / Wide)
# ---------------------------------------------------------------------------
CPP_TEMPLATE = r"""
#include <stdio.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#include <cuda_bf16.h>
#endif

#define CHECK(call) \
{{ \
    const cudaError_t error = call; \
    if (error != cudaSuccess) \
    {{ \
        printf("Error: %s:%d, ", __FILE__, __LINE__); \
        printf("code:%d, reason: %s\n", error, cudaGetErrorString(error)); \
        exit(1); \
    }} \
}}

// 注意：这里 r0-r7 使用目标类型 (DST_TYPE)，val 使用源类型 (SRC_TYPE)
// 约束符也分开了：DST_CONSTRAINT 和 SRC_CONSTRAINT
#define OP_ASM \
    asm volatile ("{ASM_BODY}" : "+{DST_CONSTRAINT}"(r0) : "{SRC_CONSTRAINT}"(val) {EXTRA_ARGS}); \
    asm volatile ("{ASM_BODY}" : "+{DST_CONSTRAINT}"(r1) : "{SRC_CONSTRAINT}"(val) {EXTRA_ARGS}); \
    asm volatile ("{ASM_BODY}" : "+{DST_CONSTRAINT}"(r2) : "{SRC_CONSTRAINT}"(val) {EXTRA_ARGS}); \
    asm volatile ("{ASM_BODY}" : "+{DST_CONSTRAINT}"(r3) : "{SRC_CONSTRAINT}"(val) {EXTRA_ARGS}); \
    asm volatile ("{ASM_BODY}" : "+{DST_CONSTRAINT}"(r4) : "{SRC_CONSTRAINT}"(val) {EXTRA_ARGS}); \
    asm volatile ("{ASM_BODY}" : "+{DST_CONSTRAINT}"(r5) : "{SRC_CONSTRAINT}"(val) {EXTRA_ARGS}); \
    asm volatile ("{ASM_BODY}" : "+{DST_CONSTRAINT}"(r6) : "{SRC_CONSTRAINT}"(val) {EXTRA_ARGS}); \
    asm volatile ("{ASM_BODY}" : "+{DST_CONSTRAINT}"(r7) : "{SRC_CONSTRAINT}"(val) {EXTRA_ARGS});

#define OP_32    OP_ASM OP_ASM OP_ASM OP_ASM
#define OP_128   OP_32 OP_32 OP_32 OP_32
#define OP_512   OP_128 OP_128 OP_128 OP_128
#define OP_1024  OP_512 OP_512

// 输出指针使用 DST_TYPE
__global__ void benchmark_ops_per_cycle(int iterations, long long *duration_cycles, {CPP_DST_TYPE} *output) {{
    // 初始化源数据 (使用 SRC_TYPE)
    // 引入虚假依赖，防止编译器优化
    {CPP_SRC_TYPE} val = ({CPP_SRC_TYPE})1; 
    if (output != nullptr) {{
        val = val + ({CPP_SRC_TYPE})((unsigned long long)output & 1);
    }}
    
    // 初始化目标寄存器 (使用 DST_TYPE)
    {CPP_DST_TYPE} r0 = ({CPP_DST_TYPE})threadIdx.x;
    {CPP_DST_TYPE} r1 = r0 + ({CPP_DST_TYPE})1;
    {CPP_DST_TYPE} r2 = r0 + ({CPP_DST_TYPE})2;
    {CPP_DST_TYPE} r3 = r0 + ({CPP_DST_TYPE})3;
    {CPP_DST_TYPE} r4 = r0 + ({CPP_DST_TYPE})4;
    {CPP_DST_TYPE} r5 = r0 + ({CPP_DST_TYPE})5;
    {CPP_DST_TYPE} r6 = r0 + ({CPP_DST_TYPE})6;
    {CPP_DST_TYPE} r7 = r0 + ({CPP_DST_TYPE})7;

    asm volatile("bar.sync 0;"); 

    long long start_clock = 0;
    if (threadIdx.x == 0) {{
        start_clock = clock64();
    }}

    asm volatile("":::"memory");

    #pragma unroll 1
    for (int i = 0; i < iterations; ++i) {{
        OP_1024
    }}

    asm volatile("":::"memory");

    if (threadIdx.x == 0) {{
        long long end_clock = clock64();
        *duration_cycles = (end_clock - start_clock);
    }}

    output[threadIdx.x] = ({CPP_DST_TYPE})(r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7);
}}

int main(int argc, char **argv) {{
    int dev = 0;
    CHECK(cudaSetDevice(dev));
    
    long long ops_per_loop = 1024; 
    int iterations = 10000; 
    int threads_per_block = 256;
    int blocks = 1;

    long long *d_duration;
    {CPP_DST_TYPE} *d_output; // 输出 Buffer 使用 DST_TYPE
    CHECK(cudaMalloc(&d_duration, sizeof(long long)));
    CHECK(cudaMalloc(&d_output, sizeof({CPP_DST_TYPE}) * threads_per_block * blocks));

    benchmark_ops_per_cycle<<<blocks, threads_per_block>>>(100, d_duration, d_output);
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));
    benchmark_ops_per_cycle<<<blocks, threads_per_block>>>(iterations, d_duration, d_output);
    CHECK(cudaEventRecord(stop));
    
    CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    double seconds = milliseconds / 1000.0;

    long long h_duration_cycles;
    CHECK(cudaMemcpy(&h_duration_cycles, d_duration, sizeof(long long), cudaMemcpyDeviceToHost));

    long long total_ops_in_block = (long long)threads_per_block * ops_per_loop * iterations;
    double tflops = (double)total_ops_in_block / seconds / 1e12;
    double ops_per_cycle = 0;
    if (h_duration_cycles > 0) {{
         ops_per_cycle = (double)total_ops_in_block / (double)h_duration_cycles;
    }}
    
    printf("DATA|%d|%d|%lld|%lld|%lld|%lld|%.6f|%.4f\n", 
        threads_per_block * blocks, 
        iterations, 
        ops_per_loop, 
        total_ops_in_block,
        h_duration_cycles, 
        h_duration_cycles, 
        tflops, 
        ops_per_cycle
    );
    
    cudaFree(d_duration);
    cudaFree(d_output);
    return 0;
}}
"""

# ---------------------------------------------------------------------------
# 2. 类型映射 (Type Map)
# ---------------------------------------------------------------------------
TYPE_MAP = {
    # Float
    '.f64':   ('double', 'd'),
    '.f32':   ('float', 'f'),
    '.f16':   ('unsigned short', 'h'),
    '.bf16':  ('unsigned short', 'h'),
    # Int Standard
    '.s64':   ('long long', 'l'),
    '.u64':   ('unsigned long long', 'l'),
    '.b64':   ('unsigned long long', 'l'),
    '.s32':   ('int', 'r'),
    '.u32':   ('unsigned int', 'r'),
    '.b32':   ('unsigned int', 'r'),
    # Int Small
    '.s16':   ('short', 'h'),
    '.u16':   ('unsigned short', 'h'),
    '.b16':   ('unsigned short', 'h'),
    '.s8':    ('int', 'r'),
    '.u8':    ('unsigned int', 'r'),
    '.b8':    ('unsigned int', 'r'),
    # Vector
    '.f16x2': ('int', 'r'),
    '.bf16x2':('int', 'r'),
    '.u16x2': ('int', 'r'),
    '.s16x2': ('int', 'r'),
    '.f32x2': ('double', 'd'),
    # Predicate
    '.pred':  ('int', 'r') 
}

# ---------------------------------------------------------------------------
# 3. 核心解析逻辑
# ---------------------------------------------------------------------------
def detect_gpu_arch():
    temp_src = "detect_sm.cu"
    temp_bin = "detect_sm"
    if os.name == 'nt': 
        temp_bin += ".exe"

    print("[Info] Detecting GPU Architecture via NVCC/Runtime...")

    try:
        with open(temp_src, "w") as f:
            f.write(DETECT_ARCH_CODE)
        
        compile_cmd = ["nvcc", temp_src, "-o", temp_bin]
        subprocess.run(compile_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        run_cmd = [f"./{temp_bin}"] if os.name != 'nt' else [temp_bin]
        result = subprocess.run(run_cmd, capture_output=True, text=True, check=True)
        output = result.stdout.strip()
        
        match = re.search(r"Compute Capability:\s*(\d+)\.(\d+)", output)
        if match:
            major = match.group(1)
            minor = match.group(2)
            detected_arch = f"sm_{major}{minor}"
            print(f"[Success] Detected: {detected_arch} ({output.splitlines()[0]})")
            return detected_arch
        else:
            print(f"[Warning] Could not parse output: {output}")

    except Exception as e:
        print(f"[Error] Exception during detection: {e}")
    finally:
        if os.path.exists(temp_src): os.remove(temp_src)
        if os.path.exists(temp_bin): os.remove(temp_bin)
        if os.name == 'nt':
            lib_file = temp_bin.replace('.exe', '.lib')
            exp_file = temp_bin.replace('.exe', '.exp')
            if os.path.exists(lib_file): os.remove(lib_file)
            if os.path.exists(exp_file): os.remove(exp_file)

    print("[Fallback] Defaulting to sm_90")
    return "sm_90"

def parse_and_clean_definitions(text):
    """
    提取变量定义（支持 A = B = { ... } 格式），并返回清理后的文本。
    """
    defs = {}
    # 1. 去除注释
    text = re.sub(r'//.*', '', text)
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.DOTALL)
    
    # 2. 定义正则：匹配 (.var = )+ { ... }; 结构
    # Group 1: 捕获整个 "Key1 = Key2 = " 链条
    # Group 2: 捕获内容 "{ ... }"
    pattern = re.compile(r"((?:\.?\w+\s*=\s*)+)\{([^}]+)\}\s*;?", re.DOTALL)
    
    def on_match(m):
        key_chain = m.group(1).strip()
        val_str_clean = m.group(2).replace('\n', ' ').replace('\r', ' ')
        
        # 提取值列表
        vals = [v.strip() for v in val_str_clean.split(',')]
        vals = [v.split('//')[0].strip() for v in vals if v.strip()]
        
        if vals:
            # 分割键链，例如 ".atype = .btype =" -> [".atype", ".btype"]
            keys = [k.strip() for k in key_chain.split('=') if k.strip()]
            
            for key in keys:
                defs[key] = vals
                    
        return "" # 从文本中移除定义部分

    cleaned_text = pattern.sub(on_match, text)
    return defs, cleaned_text

def expand_braces(text):
    match = re.search(r'\{([^{}]+)\}', text)
    if not match: return [text]
    prefix = text[:match.start()]
    suffix = text[match.end():]
    options = [o.strip() for o in match.group(1).split(',')]
    results = []
    for opt in options:
        if opt == '!': opt = '' 
        expanded_suffixes = expand_braces(suffix)
        for es in expanded_suffixes:
            results.append(prefix + opt + es)
    final_res = []
    for r in results:
        if '{' in r: final_res.extend(expand_braces(r))
        else: final_res.append(r)
    return list(set(final_res))

def generate_inst_variants(syntax_block):
    # 1. 提取定义并清理文本
    definitions, clean_block = parse_and_clean_definitions(syntax_block)
    
    # 2. 剩下的 clean_block 中应该全是指令，通过分号分割
    # 将换行符转为空格，避免多行指令出现问题
    clean_block = clean_block.replace('\n', ' ')
    
    target_templates = []
    # 通过分号分割指令
    raw_insts = clean_block.split(';')
    
    for inst in raw_insts:
        inst = inst.strip()
        if not inst:
            continue
        target_templates.append(inst)

    if not target_templates:
        return [], definitions

    # 3. 变量替换逻辑 (保持不变)
    sorted_keys = sorted(definitions.keys(), key=len, reverse=True)
    current_templates = target_templates
    
    # 对每一个变量进行笛卡尔积式的替换
    for k in sorted_keys:
        next_templates = []
        replaced_flag = False
        for temp in current_templates:
            if k in temp:
                replaced_flag = True
                values = definitions[k]
                for v in values:
                    vv = v
                    # 关键：如果模板占位符是 .XXX，而替换值是 hi/eq/... 这种裸 token，
                    # 那它其实是 opcode 后缀，应该补成 .hi / .eq
                    if k.startswith('.') and vv and (not vv.startswith('.')) and vv != '!':
                        vv = '.' + vv
                    next_templates.append(temp.replace(k, vv))
            else:
                next_templates.append(temp)
        if replaced_flag:
            current_templates = next_templates

    # 4. 括号展开逻辑 (保持不变)
    final_insts = []
    for inst in current_templates:
        expanded = expand_braces(inst)
        for ex_inst in expanded:
            # 清理残留的大括号
            clean = re.sub(r'\{[^{}]+\}', '', ex_inst)
            clean = re.sub(r'\s+', ' ', clean).strip()
            if clean:
                final_insts.append(clean)
                
    return list(set(final_insts)), definitions

def analyze_instruction_info(inst_str):
    inst_str = inst_str.strip()
    try:
        parts = inst_str.split(' ', 1)
        opcode_part = parts[0]
        args_part = parts[1]
        args = [x.strip() for x in args_part.split(',')]
    except:
        return 0, 0, "unknown", "unknown"

    input_num = max(0, len(args) - 1)
    output_num = 1
    
    # 1. 在 opcode 中寻找所有匹配的类型
    matches = []
    for t in TYPE_MAP.keys():
        idx = opcode_part.find(t)
        if idx != -1:
            matches.append((idx, t))
    
    # 过滤和排序逻辑
    final_matches = []
    if matches:
        matches.sort(key=lambda x: (x[0], -len(x[1])))
        curr_end = -1
        for idx, t in matches:
            if idx >= curr_end:
                final_matches.append(t)
                curr_end = idx + len(t)
    
    if not final_matches:
        return input_num, output_num, "unknown", "unknown"
    
    # 2. 确定基础类型
    in_t = "unknown"
    out_t = "unknown"

    if len(final_matches) == 1:
        # Case A: 只有一个类型 (e.g. add.s32) -> In=s32, Out=s32
        in_t = out_t = final_matches[0].replace('.', '')
    else:
        # Case B: 有两个类型 (e.g. cvt.u32.f32) -> Out=u32, In=f32
        out_t = final_matches[0].replace('.', '')
        in_t = final_matches[1].replace('.', '')

    # =======================================================
    # FIX: 在这里统一处理 Wide 逻辑
    # =======================================================
    if '.wide' in opcode_part and in_t == out_t:
        wide_promotion_map = {
            's8': 's16', 'u8': 'u16',
            's16': 's32', 'u16': 'u32',
            'b16': 'b32', 
            's32': 's64', 'u32': 'u64',
            'b32': 'b64' # 增加 b32 支持
        }
        if in_t in wide_promotion_map:
            out_t = wide_promotion_map[in_t]

    return input_num, output_num, in_t, out_t

# ===========================================================================
# 对 CSV 结果进行排序
# ===========================================================================
def sort_csv_report(report_file):
    """
    读取生成的 CSV，按照:
    1. PTX Instruction (升序)
    2. Input_Type (自定义顺序: Int -> Float, Small -> Large)
    进行排序并重写文件。
    """
    if not os.path.exists(report_file):
        return

    print(f"Sorting results in {report_file}...")
    
    data = []
    fieldnames = []
    
    try:
        with open(report_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            data = list(reader)
    except Exception as e:
        print(f"[Warning] Failed to read CSV for sorting: {e}")
        return

    if not data:
        return

    # 排序逻辑
    data.sort(key=lambda x: (
        x.get('PTX Instruction', ''),  # 第一关键字：指令名称
        TYPE_SORT_MAP.get(x.get('Input_Type', ''), 999),  # 第二关键字：类型权重
        x.get('Actual Executed Inst', '')
    ))

    try:
        with open(report_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)
        print("Sorting complete.")
    except Exception as e:
        print(f"[Error] Failed to save sorted CSV: {e}")

def sanitize_filename(s: str) -> str:
    s = s.replace('.', '_').replace('|', '_').replace(',', ' ')
    s = re.sub(r'[\[\]{}()]+', '', s)          # 去掉 [] {} ()
    s = re.sub(r'[^0-9A-Za-z_ ]+', '_', s)     # 其它奇怪符号变 _
    s = re.sub(r'\s+', '_', s)                # 空格变 _
    s = re.sub(r'_+', '_', s).strip('_')      # 合并多余 _
    return s

# ---------------------------------------------------------------------------
# 4. 主程序
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Generate benchmarks.")
    
    parser.add_argument("csv_file", nargs='?', default=os.path.join("examples", "instruction.csv"), help="Path to CSV")
    parser.add_argument("--out", default=None, help="Output parent dir")
    parser.add_argument("--arch", default=None, help="Arch (e.g. sm_90)")
    parser.add_argument("--run", action="store_true", help="Run benchmarks")
    
    args = parser.parse_args()

    target_arch = args.arch
    if target_arch is None:
        target_arch = detect_gpu_arch()
        print(f"Target Architecture set to: {target_arch}")

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = args.out if args.out else f"results/benchmarks_{timestamp}"

    src_dir = os.path.join(base_dir, "gen_benchmarks")
    bin_dir = os.path.join(base_dir, "bin_benchmarks")
    result_dir = base_dir
    
    # 手动用例目录 (在当前脚本运行目录下)
    manual_src_dir = "manual_cases" 

    if not os.path.exists(args.csv_file):
        print(f"Error: {args.csv_file} not found.")
        return

    os.makedirs(src_dir, exist_ok=True)
    os.makedirs(bin_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)
    # 如果手动目录不存在，创建一个空的，方便用户放文件
    os.makedirs(manual_src_dir, exist_ok=True) 

    print(f"Parent Directory : {base_dir}")
    print(f"Manual Directory : {manual_src_dir}")
    print(f"Target Arch      : {target_arch}")
    print("--------------------------------------------------")

    count_generated = 0
    generated_map = {} 
    seen_combinations = set()
    skip_log = [] 
    
    print("Generating .cu files...")
    with open(args.csv_file, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            csv_inst_name = row.get('instruction', '').strip()
            syntax_block = row.get('syntax', '').strip()
            if not syntax_block: continue

            concrete_instructions, definitions = generate_inst_variants(syntax_block)
            concrete_instructions.sort(key=len)

            for inst_str in concrete_instructions:
                inst_str = re.sub(r'\.{2,}', '.', inst_str)
                inst_str = re.sub(r'\s+', ' ', inst_str).strip()
                if ' ' not in inst_str: continue

                # =======================================================
                # 1. 取消过滤逻辑
                # =======================================================
                # if '.wide' in inst_str: continue  <-- 注释掉
                # if '.hi' in inst_str: continue    <-- 注释掉
                if any(x in inst_str for x in ['.rz', '.rm', '.rp']): continue

                try:
                    op_part, args_part = inst_str.split(' ', 1)
                    operands = [a.strip() for a in args_part.split(',')]
                    num_operands = len(operands)
                except ValueError: continue 

                # =======================================================
                # 2. 类型分析
                # =======================================================
                # 1. 获取类型 (analyze_instruction_info 内部已经处理了 s32->s64 的提升)
                in_num, out_num, final_in_type, final_out_type = analyze_instruction_info(inst_str)
                
                if final_in_type == "unknown":
                    continue

                # =======================================================
                # 判断是否为 wide 指令 (为了给下面的 ASM Body 用)
                # =======================================================
                is_wide = '.wide' in inst_str

                # 构造查表 Key
                key_in = '.' + final_in_type
                key_out = '.' + final_out_type
                
                if key_in not in TYPE_MAP or key_out not in TYPE_MAP:
                    continue

                src_cpp_type, src_constraint = TYPE_MAP[key_in]
                dst_cpp_type, dst_constraint = TYPE_MAP[key_out]

                # =======================================================
                # 3. ASM Body 生成 (针对 mad.wide 特殊处理)
                # =======================================================
                asm_body = ""
                
                # 默认模式
                if num_operands == 2: asm_body = f"{op_part} %0, %0;"
                elif num_operands == 3: asm_body = f"{op_part} %0, %0, %1;"
                
                elif num_operands == 4: 
                    if is_wide:
                        # mad.wide d, a, b, c;
                        # d, c 是 Wide (对应 %0)
                        # a, b 是 Narrow (对应 %1)
                        # 所以参数顺序应该是 Dest(w), Src1(n), Src2(n), Src3(w)
                        asm_body = f"{op_part} %0, %1, %1, %0;"
                    else:
                        # 普通指令
                        asm_body = f"{op_part} %0, %0, %1, %1;"
                        
                elif num_operands == 5: asm_body = f"{op_part} %0, %0, %1, %1, %1;"
                else: continue

                # =======================================================
                # 4. 填充模板
                # =======================================================
                code = CPP_TEMPLATE.format(
                    INSTRUCTION_STR=inst_str,
                    ASM_BODY=asm_body,
                    # 这里改为分别传入 SRC 和 DST 的信息
                    DST_CONSTRAINT=dst_constraint,
                    SRC_CONSTRAINT=src_constraint,
                    CPP_DST_TYPE=dst_cpp_type,
                    CPP_SRC_TYPE=src_cpp_type,
                    EXTRA_ARGS=""
                )
                
                safe_opcode = sanitize_filename(op_part)
                safe_args   = sanitize_filename(args_part)
                filename = f"{safe_opcode}_{safe_args}"
                if len(filename) > 120: filename = filename[:120]
                
                full_src_path = os.path.join(src_dir, f"{filename}.cu")
                
                if filename not in generated_map:
                    with open(full_src_path, "w") as out_f:
                        out_f.write(code)
                        count_generated += 1
                    
                    generated_map[filename] = (inst_str, csv_inst_name)

    print(f"Generated {count_generated} unique .cu files.")
    with open(os.path.join(base_dir, "skipped_instructions.log"), "w") as f:
        f.write("\n".join(skip_log))

    print("Starting Compilation...")
    count_compiled = 0
    compiled_binaries = []      # 存储所有编译成功的二进制文件名
    failed_compilations = []    # 存储失败信息
    
    # 追踪哪些文件是手动编译成功的，用于防止自动生成的代码覆盖
    manual_success_set = set()

    # ===========================================================================
    # PHASE 1: 优先编译 Manual Cases
    # ===========================================================================
    manual_files = [f for f in os.listdir(manual_src_dir) if f.endswith(".cu")]
    if manual_files:
        print(f"[Priority] Found {len(manual_files)} manual cases. Compiling first...")
        
        for idx, filename in enumerate(manual_files):
            src_path = os.path.join(manual_src_dir, filename)
            bin_name = os.path.splitext(filename)[0]
            bin_path = os.path.join(bin_dir, bin_name) # 输出到统一的 bin 目录

            cmd = ["nvcc", "-O3", "-w", f"-arch={target_arch}", src_path, "-o", bin_path]

            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)
                # 成功
                count_compiled += 1
                compiled_binaries.append(bin_name)
                manual_success_set.add(bin_name) # 标记为手动成功
                print(f"  [Manual OK] {filename}")
            except subprocess.CalledProcessError as e:
                # 手动编译失败，必须要记录
                err_output = e.stderr.strip()
                lines = err_output.split('\n')
                truncated_msg = "\n".join(lines[:10]) + (f"\n... [{len(lines)-10} more]..." if len(lines)>10 else "")
                failed_compilations.append((f"MANUAL_{filename}", truncated_msg))
                print(f"  [Manual FAIL] {filename}")

    # ===========================================================================
    # PHASE 2: 编译自动生成的代码 (Generated Benchmarks)
    # ===========================================================================
    files = [f for f in os.listdir(src_dir) if f.endswith(".cu")]
    total_files = len(files)

    for idx, filename in enumerate(files):
        bin_name = os.path.splitext(filename)[0]
        
        # 如果该文件已在 Phase 1 中编译成功，则跳过
        if bin_name in manual_success_set:
            # 这里的逻辑是：既然手动版已经生成了 bin，我们就使用那个 bin。
            # 我们不编译现在的这个自动生成版本，也不记录它的潜在失败。
            continue

        src_path = os.path.join(src_dir, filename)
        bin_path = os.path.join(bin_dir, bin_name)

        cmd = ["nvcc", "-O3", "-w", f"-arch={target_arch}", src_path, "-o", bin_path]

        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            count_compiled += 1
            compiled_binaries.append(bin_name)
        except subprocess.CalledProcessError as e:
            # 只有当它不是 Manual 覆盖的 Case 时，才记录失败
            err_output = e.stderr.strip()
            lines = err_output.split('\n')
            truncated_msg = "\n".join(lines[:10]) + (f"\n... [{len(lines)-10} more]..." if len(lines)>10 else "")
            failed_compilations.append((filename, truncated_msg))
        
        if (idx + 1) % 10 == 0:
            print(f"Compiling Generated [{idx+1}/{total_files}]...", end='\r')

    print(f"\nCompilation Finished: {count_compiled} Success, {len(failed_compilations)} Failed.")

    if failed_compilations:
        fail_log_path = os.path.join(base_dir, "compile_failures.log")
        with open(fail_log_path, "w") as f:
            for fname, err in failed_compilations:
                f.write(f"=== {fname} ===\n")
                f.write(err)
                f.write("\n----------------------------\n")
        print(f"Failure details saved to: {fail_log_path}")

    # 注意：Run 逻辑会遍历 compiled_binaries 列表。
    # 无论它是来自 Manual 还是 Generated，只要在 compiled_binaries 里，都会被执行。
    # 前提是 manual 的文件名必须和 generated 的文件名一致（或者其 key 能在 generated_map 找到），
    # 否则 generated_map.get(bin_name) 会返回 None，导致无法生成 CSV 报告。
    
    if args.run and count_compiled > 0:
        report_filename = f"result_{timestamp}.csv"
        report_file = os.path.join(result_dir, report_filename)
        print(f"Running benchmarks -> {report_file}")

        csv_columns = [
            "PTX Instruction", "Actual Executed Inst", 
            "Input_Num", "Output_Num", "Input_Type", "Output_Type",
            "Total Threads", "Iterations", "Unroll Factor", "Total Ops", 
            "Block Execution Cycles", "Total Cycles", "TFLOPS", "Ops/Cycle/SM"
        ]

        try:
            with open(report_file, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=csv_columns)
                writer.writeheader()
        except PermissionError:
            print("[ERROR] CSV file locked.")
            return

        total_bins = len(compiled_binaries)
        
        for i, bin_name in enumerate(compiled_binaries):
            bin_path = os.path.join(bin_dir, bin_name)
            if os.name == 'nt': bin_path += ".exe"

            # 关键点：Runner 需要依赖 generated_map 来获取指令元数据
            # 如果是手动添加的文件，务必保证文件名能对应到 generated_map 中的 key
            # 也就是通过 CSV 生成步骤产生了同名的 Key。
            info = generated_map.get(bin_name)
            
            if not info: 
                # 如果手动加了一个 CSV 里没有的新指令，这里会跳过
                # 如果想支持纯新增指令，需要手动构造 info，但目前逻辑假设是修复既有指令
                continue
            
            full_inst_str, original_csv_name = info
            in_num, out_num, in_type, out_type = analyze_instruction_info(full_inst_str)

            print(f"[{i+1}/{total_bins}] {bin_name:<50}", end='\r', flush=True)

            try:
                result = subprocess.run([bin_path], capture_output=True, text=True, check=True, timeout=20)
                output = result.stdout
                
                match = re.search(r"DATA\|(\d+)\|(\d+)\|(\d+)\|(\d+)\|(\d+)\|(\d+)\|([\d\.]+)\|([\d\.]+)", output)
                
                if match:
                    row_data = {
                        "PTX Instruction": original_csv_name, 
                        "Actual Executed Inst": full_inst_str, 
                        "Input_Num": in_num,
                        "Output_Num": out_num,
                        "Input_Type": in_type,
                        "Output_Type": out_type,
                        "Total Threads": match.group(1),
                        "Iterations": match.group(2),
                        "Unroll Factor": match.group(3),
                        "Total Ops": match.group(4),
                        "Block Execution Cycles": match.group(5),
                        "Total Cycles": match.group(6),
                        "TFLOPS": f"{float(match.group(7)):.4f}",
                        "Ops/Cycle/SM": f"{float(match.group(8)):.4f}"
                    }
                    try:
                        with open(report_file, 'a', newline='', encoding='utf-8') as csvfile:
                            writer = csv.DictWriter(csvfile, fieldnames=csv_columns)
                            writer.writerow(row_data)
                    except: pass
            except subprocess.TimeoutExpired:
                print(f"\n[Timeout] {bin_name}")
            except subprocess.CalledProcessError:
                print(f"\n[Runtime Error] {bin_name}")

        print(f"\nDone! Saved to {report_file}")
        sort_csv_report(report_file)

if __name__ == "__main__":
    main()

# python3 generatev3.py ./examples/instruction.csv --run
