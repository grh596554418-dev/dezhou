from replay57 import *
import unittest
class Replay(unittest.TestCase):
 def test_match(self):
    d=json.loads((dest/'summary.json').read_bytes())
    k=next(n['conditions'] for n in d['nodes'] if n['id']=='49/open')
    x=d['examples']['main_36']['point']
    s=compare(x,k)
    self.assertEqual((x['hand'],x['seq'],s['prefix'],s['stacks'],s['game']),(5,9,'=','!','!'))
    ok=dict(x,game='standard',stacks=[123]*9,confirmed_rules=k['rules'],tree=k['tree'],range_model=k['range_model'],utility=k['utility'],private_cards=['Ah','Ks'],private_source='at_decision',order=k['order'],forced_verified=True)
    self.assertTrue(matches(ok,k,compare(ok,k)))
    for f,v in [('game','classic_squid'),('prefix',[]),('actor',None),('pot_assuming_ante',37),('private_source','showdown'),('future',True),('street','river'),('tree',None),('confirmed_rules',{}),('events',[[10]])]:
        bad=dict(ok,**{f:v})
        self.assertFalse(matches(bad,k,compare(bad,k)),f)
 def test_prefix(self):
    with closing(ro(src)) as c:
        h=dict(c.execute('select * from hands where id=1').fetchone())
        rr=list(c.execute('select * from roster where hand_id=1'))
        e=[dict(x) for x in c.execute('select * from events where hand_id=1 order by seq')]
        p=list(points(h,rr,e))
        i=next(i for i,r in enumerate(p) if r['street']=='flop')
        self.assertEqual(len(p[i]['board']),3)
        h['board_raw']=h['board_raw'][:8]+',As,Ac'
        e=[x for x in e if x['seq']<=p[i]['seq']]
        e[-1].update(amount=9999,kind='raise')
        self.assertEqual(p[i],list(points(h,rr,e))[-1])
 def test_scan(self):
    d=json.loads((dest/'summary.json').read_bytes())
    self.assertEqual(d['before'],d['after']);self.assertEqual(d['before'],sha(src))
    with gzip.open(dest/'points.jsonl.gz','rt',encoding='utf8') as f:
        for row in map(json.loads,f):
            x=row['point']
            self.assertIsNone(x['private_cards'])
            self.assertTrue(all(z[0]<x['seq'] for z in x['events']))
            self.assertEqual(len(row['tests']),len(d['nodes']))
            if d['hands'][str(x['hand'])]['source'] in [8,9,10,11]:self.assertTrue(row['group'].startswith('holdout'))
if __name__=='__main__':
    d=json.loads((dest/'summary.json').read_bytes())
    lines=['# 5.7 离线历史前缀审核','','正式历史库只读，未训练、未写库、未调用面板。前后 SHA-256 一致：'+d['before'],'','按已审核状态、内容哈希、外部键及非空去重键过滤。215手内容指纹均独立。8、9号来源按原片哈希隔离，10、11号按表内视频别名及外部键隔离，含 vid_1205 的14手。隔离组只列覆盖。','','|分组|手数|行动前缀|条件底池可算|盲注人数位置相符|严格公开部分可比|精确|','|---|---|---|---|---|---|---|']
    for k,x in d['counts'].items():
        lines.append('|'+k+'|'+'|'.join(str(x.get(f,0)) for f in ['hands','points','priced','same_seat_context','partial','exact'])+'|')
    lines+=['','## 实例与缺口','','第5手第9事件前，强制注3和6，UTG至CO六家依次弃牌，轮到BTN，九人发牌、三人在局。假设每人前注3得36，与49/open公开前缀相符。真实筹码非统一123，且经典鱿鱼不同于纯筹码目标。没有决策时底牌证据，不输出动作。','','3/6主组：22个前缀具备本扫描的公开字段，未逐项证明合法动作。2481个发牌及顺序未核，2489个历史金额或语义缺失，2683个起始筹码未知，62个牌面缺失，14个含推断行动。缺项可重叠。515个转河前缀没有对应街次根节点，不能用翻牌模型根代替内部状态。旧库原始金额字符串不当作已审核金额。','','条件底池仅对3/6经典局按前注3及已绑定金额重建。部分可比要求同一节点的盲注、街次、人数、位置、底池及行动前缀相符，排除推断和缺顺序；允许筹码未知。模型精确还要求牌面、筹码、玩法、当时底牌证据、已核实规则、下注树、范围和效用。库中未发现可绑定到相应行动前的底牌时间证据，未使用事后展示。本次枚举各行动人，非本方行动窗口数。','','summary.json 含来源、节点、字段顺序、各层计数及真例。points.jsonl.gz 每行 tests 与 nodes 同序，- 为街次不同，其余按 fields 逐字符记录，= 相同，! 冲突，? 未知。any_ 系列为各字段独立存在可比节点，不代表同时匹配。','','5.5 归因纠正：5人和8人局1、2号无鱼时只有2号策略发生改变，首座收益下降是对手适应的结果，不能归因于1号自身更改。','复跑 rerun57.cmd。']
    (dest/'report.md').write_text('\n'.join(lines),'utf8')
    unittest.main()

