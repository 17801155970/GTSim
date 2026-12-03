"""Generate the reviewable case manifests/entry points without Torch or a card."""
import argparse
import json
from pathlib import Path
from model_cases import important_cases

ROOT=Path(__file__).resolve().parent
ENTRY='''"""Run this exact hardware case; inputs/results are described in case.json."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from run_one import main
if __name__=='__main__':
    main(HERE)
'''


def artifacts():
    index=[]
    for spec in important_cases():
        name=spec['name']
        category={'tilelang':'tilelang','pytorch_model':'pytorch'}[spec['backend']]
        folder=ROOT/category/name
        sources=['../../source/config.json','../../source/provenance.json',
                 '../../source/kernel.py' if spec['backend']=='tilelang' else '../../source/model.py']
        manifest=dict(schema='deepseek-hardware-case-v1',id=name,status='ready_for_intranet_validation',
                      spec=spec,source_files=sources,runner='../../deepseek_v41.py',
                      input_generation=dict(seed=7,kind='synthetic',saved_as='tensors.pt'),
                      hardware_validation='not_run_here_no_PPU',measured_us=None,
                      simulation_artifact='exported_at_run_time' if spec['backend']=='tilelang' else 'no_TileLang_TIR')
        yield folder/'case.json',json.dumps(manifest,indent=2,ensure_ascii=False)+'\n'
        yield folder/'run.py',ENTRY
        shape=json.dumps(spec['shapes'],ensure_ascii=False)
        options=json.dumps(spec['options'],ensure_ascii=False)
        readme=f'''# {name}

- 来源操作：`{spec['source_symbol']}`；执行后端：`{spec['backend']}`。
- 精确参数：`{shape}`。
- 选项：`{options}`。
- 逻辑张量／矩阵维度：`{json.dumps(spec.get('logical_shapes',spec['shapes']),ensure_ascii=False)}`。
- 官方固定维度保持发布版；token数/batch/上下文是本套件选定，TP=1。输入是确定性合成数据，不需要模型权重。
- [case.json](case.json) 关联源码、输入生成及状态；[固定来源](../../source/provenance.json)。
- [官方 kernel](../../source/kernel.py) / [官方 model.py](../../source/model.py) 在公共source目录原样保存，避免每个shape复制整份源码。

在已配置SAIL SDK的内网容器中，从此目录执行：

```bash
python3 run.py plan
python3 run.py /home/USER/results/{name}-001
python3 run.py /home/USER/results/{name}-acu-001 --acu
```

将USER替换为分配的用户目录，输出必须是新目录。计时默认graph；若平台不支持，可在新目录显式加 `--timing event`。运行过程先校验再计时，失败返回非零。详细步骤和输出字段见 [实卡说明](../../README.md)。

当前状态：已提供运行入口，尚未在PPU验证；不填造实测时间。TileLang项运行后导出同次编译的TIR；PyTorch项记录官方表达式、输入与多kernel耗时，不产生TileLang TIR。
'''
        yield folder/'README.md',readme
        index.append(dict(id=name,group=spec['group'],backend=spec['backend'],manifest=f'{category}/{name}/case.json',readme=f'{category}/{name}/README.md'))
    yield ROOT/'index.json',json.dumps(dict(schema='deepseek-hardware-catalog-v1',cases=index),indent=2)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    changed=[]
    for path,content in artifacts():
        if path.exists() and path.read_text(encoding='utf-8')==content:
            continue
        if args.check:
            changed.append(str(path.relative_to(ROOT)))
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(content,encoding='utf-8',newline='\n')
    if changed:
        raise SystemExit('Outdated generated case files: '+', '.join(changed))
    print(f'{len(important_cases())} hardware cases '+('verified' if args.check else 'generated'))


if __name__=='__main__':
    main()
