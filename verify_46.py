"""Run from project root with pinned dependencies. --check reuses solve artifacts."""
from pathlib import Path
import json,sys,subprocess,hashlib
def run(*args):subprocess.run([sys.executable,*args],check=True)
if not sys.flags.optimize==0:raise RuntimeError('Assertions required')
if '--check' not in sys.argv:
    for file in ('preflop_study.py','solve_restricted_river.py','solve_three_seat.py','offline_street_study.py','offline_multi.py'):run(file)
run('verify_a1122_exact.py')
run('-m','unittest','tests.test_preflop_study','tests.test_offline_street_study','tests.test_multi_validation')
r=Path('poker_ai_pro_reports')
def read(path):return json.loads((r/path).read_bytes())
p=read('preflop_library_42/summary.json')
m=read('offline_43_44/multi.json')
f=m['four']
assert len(m['population'])==14 and f['max_gain']<1e-8
lines=['# 离线研究 4.1–4.6 验收','','九座基准 3/6，每位前注 3。短桌按实发人数收前注。抽水假设为有效底池的 3%，整手封顶 18，金额连续，不做筹码取整。所有输出限研究，未连接面板。','',
'## 组合和翻前','','169 类、1326 组合，支持死牌和权重。六个局面，每个本方 169 类、对方 6 类，其他人固定弃牌。以下为训练与独立抽样各方最大单边偏离收益，单位筹码。每对牌类每批 1600 次，零值不能证明真实均衡。','']
for name,v in p.items():lines.append(f"- {name} 训练 {max(v['train']):.6f}，验证 {max(v['test']):.6f}")
lines+=['','## 真实前缀与假设范围','']
for case in ['river','a1122','b3058']:
    d='solver_v47_'+case+'/'
    man=read(d+'manifest.json')
    for k in ['configuration','result']:
        assert hashlib.sha256((r/d/man[k]['file']).read_bytes()).hexdigest()==man[k]['sha256']
    lines.append(f"- {case} 最大偏离 {man['actual_gap_bb']*6:.4g} 筹码。仅受限策略、无鱿鱼效用。")
lines+=['','## 多人跨街','','原死钱和退款测试保留。下列为各人数全员入池并摊牌，翻后从下注 12 开始，翻前第三座加到 60，第二座短全下。每组两批独立公共牌各 128 次。偏移为逐座 EV 均值差的最大绝对值，非收敛证明。','','|人数|场景|主池人数|独立偏移|最大标准误|','|---|---|---|---|---|']
for x in m['population']:
    num=len(x['trace']['layers'][0]['eligible'])
    assert num==x['n']
    name='翻前60' if x['pre'] else '翻后12'
    lines.append(f"|{num}|{name}|{num}|{x['max_shift']:.3f}|{max(max(b['se']) for b in x['batches']):.3f}|")
lines+=['',f"四人固定底牌小树枚举 1640 个有序转河、16 种策略，选中 {f['profiles'][f['selected']]}，最大单边偏离 {f['max_gain']:.8g}。首位 0 过牌、1 下注 12，其余面对下注 0 弃牌、1 跟注，随后过牌到底。首位过牌时其余响应不触发。其他人数仅固定策略。",'','## 九座经典鱿鱼','','末位未持鱼者付 288，其他八人各得 36。两位无鱼时，equal 假设各半付款，solo_main 假设独赢主池的无鱼者获最后一只，否则各半。未确认规则返回未知。以下是第 1 座相对弃牌的跟注差额，1024 次配对抽样。','','|无鱼座位|情景|牌池|鱿鱼|合计|合计标准误|','|---|---|---|---|---|---|']
for v in m['squid']:
    e=v['ev_relative_to_fold']
    lines.append(f"|{v['missing']}|{v['award']}|{e['chips']:.3f}|{e['squid']:.3f}|{e['total']:.3f}|{v['se']:.3f}|")
lines+=['','合成底牌固定，抽样仅涵盖未来牌变化。未验证的获鱼规则、手牌范围、真实反应及有限策略外的偏离均未计入误差。未来牌隔离、短全下边池、退款、死钱和终局守恒由断言及专项测试检查。','', '在项目根目录运行 rerun_46.cmd 完整复跑，或 python verify_46.py --check 复核已有产物。']
(r/'offline_43_44/report_46.md').write_text('\n'.join(lines),'utf8')

