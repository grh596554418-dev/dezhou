from research56 import *
with db() as c:
    rows=[dict(r) for r in c.execute('select id,status,street,n,game,risk from study order by id')]
    files=dict(c.execute('select path,sha256 from asset'))
for row in rows:row['risk']=json.loads(row['risk'])
summary=dict(counts=dict(Counter(r['status'] for r in rows)),source_count=len(files),sources=files,entries=rows,database_sha256=sha(DB.read_bytes()))
(D/'inventory.json').write_text(dump(summary),'utf8')
k=inspect('extra/5')['conditions']
(D/'example.json').write_text(dump(k),'utf8')
assert exact(k)['id']=='extra/5'
lines=['# 5.6 离线研究策略索引','',f"共{len(rows)}条研究根策略、{len(files)}份去重路径。状态 {summary['counts']}。不接面板，全部无正式建议。",'','## 查询边界','','精确指相同研究模型根条件，包含模型输入文件摘要。不是具体录像的 Solver 节点。抽象牌面不能用真实牌面替换。不按名称、片号或近似距离放行。未知、额外字段、街次或规则不一致及源文件摘要变化均不返回精确策略。库存是当前本地文件快照，未证明外部授权或收敛。','','49 为翻前六个受限节点。410、411与第5阶段跨街策略按根存放，内部行动路径保留在policy。范围与参数编码依来源文件和原研究代码解释。抽样偏离、压力测试、首座相对收益各用原口径，缺项未补零。已知首座负向、跨批反号、不确定、旧过牌漏洞、被替代及鱿鱼未证实假设按审计隔离。没有收益对照的研究根不表示收益已证实。','','相似查询只返回同街、同玩法和同规则研究条目，按人数差排序，无策略、无EV估计。没有同口径可交换的留一标签，ev_error 为 null。历史接口只重建输入并拒绝自动映射，暂不做录像命中。','','## 在项目根目录执行','','```powershell','./rerun56.cmd','python research56.py list','python research56.py exact poker_ai_pro_reports/phase56/example.json','python research56.py similar poker_ai_pro_reports/phase56/example.json','python research56.py audit 55/5/hero_missing','python research56.py conditions extra/5','```','','API 入口为 research56.exact、similar、inspect、replay。audit/inspect 可查看隔离记录，严禁将其当作命中。构建先写临时库，再替换独立研究库。索引明细和原始文件摘要在 inventory.json。']
(D/'report.md').write_text('\n'.join(lines),'utf8')
print(summary['counts'])
