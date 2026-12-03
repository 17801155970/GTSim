from pathlib import Path
import json
D=Path(r'C:/Users/hw/Desktop/资料/仿真/PPU竞分/PPU1.5寻优原理图')
r=json.loads((Path(r'C:/Users/hw/Documents/ChatGPT/仿真/GTSim/tuning/ppu15-gather-audit/results.json')).read_bytes())
s='''<!doctype html><meta charset=utf-8><title>gather slot 回填复核</title><style>body{max-width:1200px;margin:40px auto;font:17px/1.65 Microsoft YaHei;color:#173440}td,th{padding:10px;border-bottom:1px solid #b7cbd1;text-align:left}</style><h1>稀疏注意力 gather 地址回填复核</h1><p>这项复核针对排序后的 KV 地址请求，显式建立“请求地址 → 原始 top-k slot”的映射，再把返回字节写回原 score 列。复核使用三种真实 coverage 输入，并保留重复 index、无效 -1 和尾块。</p><img src="gather-slot回填.png" width="100%"><table><tr><th>用例</th><th>KV 块</th><th>重复读取</th><th>无效 index</th><th>省略映射的错误 slot</th><th>score / 输出</th></tr>'''
for x in r['cases']:
 s+=f"<tr><td>{x['case']}</td><td>{x['blocks']}</td><td>{x['duplicate_reads']}</td><td>{x['masked_indices']}</td><td>{x['wrong_slots_without_route']}</td><td>{x['score_values']} / {x['bf16_outputs']}, mismatches {x['output_mismatches']}</td></tr>"
s+='''</table><h2>验证结论</h2><p>每个 memory response 使用 allocation operation id、源字节地址和片内偏移定位到原始 slot。随机打乱 response 到达顺序后，重组后的 KV tile 与按原 top-k 顺序直接 gather 的参考逐元素一致。在线 softmax、mask、Sink 和 BF16 输出也逐元素一致，三项共比较 98,304 个 score 值和 98,304 个 BF16 输出元素。</p><p>故可以确认排序后的地址读取不会改变 score 列语义，前提是保留 operation id 与 source address 到 slot 的映射。仅按排序后的线性序号回填会产生表中的错误。</p><p>脚本：<code>tuning/ppu15-gather-audit/verify.py</code>。原始结果：<code>results.json</code>。每个输入的映射明细保存在对应 routes.json。</p>'''
(D/'gather回填复核.html').write_text(s,encoding='utf8')
