# Poker AI Pro

阶段 4 面板、复盘示例和时延见 [阶段 4 说明](poker_ai_pro_reports/stage4.md)。默认输入已更新为 831×1475（宽×高）。桌内原生视觉仍待验，旧 H5 评估保留解码尺寸口径。

阶段 1 的离线识别、跨帧状态和人工标注复跑见 [阶段 1 说明](poker_ai_pro_reports/stage1.md)。阶段 0 的命令和审计口径仍适用。

独立离线 CLI，版本 0.1.0。默认读取本地 PNG。阶段 0 提供帧、规则配置和结构审计。视觉识别、策略和建议面板留待后续阶段。

## 环境

在项目「德州」根目录运行。使用 Python 3.11 或更高版本、标准库 SQLite 和已有的 Pillow。本机验证版本为 Python 3.11.9、SQLite 3.45.1、Pillow 13.0.0。缺少 Pillow 时运行 `python -m pip install Pillow`。新入口无需 OpenCV、Tesseract 或第三方测试框架。ADB 仅在执行获允许的真机探针时需要。

## 离线最小示例

```powershell
python -m poker_ai_pro --help
python -m poker_ai_pro --version
python -c "from PIL import Image; from pathlib import Path; from tempfile import gettempdir; p=Path(gettempdir())/'poker_pro_831x1475.png'; Image.new('RGB',(831,1475),(20,90,60)).save(p)"
python -m poker_ai_pro replay (Join-Path $env:TEMP 'poker_pro_831x1475.png')
python -m poker_ai_pro replay 'C:/path/to/png-frames' --timeout 5
python -m poker_ai_pro rules
python -m unittest discover -s tests -v
```

目录按文件名排序，仅读取当前目录的 PNG。每帧输出一行 JSON，最后输出 `end` 和帧数。文件路径和帧序号产生可复现的离线 ID。单调时钟和 UTC 时间取自读取当刻。像素为不可变 RGB8 字节，只在 Python 接口返回。内容区为未经校准的全图 `[x,y,width,height]`，尺寸不同会报告 `unsupported_size`。成功退出码为 0，受控错误为 2。常见错误还包括 `missing_file`、`no_frames`、`decode_failed`、`timeout`。离线文件读取和解码前后检查截止时刻。ADB 的阻塞调用受同一帧的剩余时限约束。

## 获允许时的单帧探针

只有已确认平台允许截图采集、并已选定设备序列号时，才执行以下命令。示例里的 ADB 路径和序列号须替换为实际值。

```powershell
python -m poker_ai_pro adb-probe --adb 'C:/platform-tools/adb.exe' --serial 'emulator-5554' --allow-capture --timeout 5
```

探针仅发出 `adb devices -l` 与 `adb -s SERIAL exec-out screencap -p`。权限未知或缺少序列号时，子进程保持未启动。设备缺失、离线、未经授权、多设备报错、超时及解码失败均有独立状态。配置排除自动点击、下注、输入注入和绕过公平竞技限制。scrcpy 无控制通道和 Windows 窗口后备预留在 `FrameSource` 合同内。本轮真机截图待验。

## 规则配置

默认读取 `poker_ai_pro/cash_3_6.json`，可用 `rules --config 路径` 校验副本。台面为 3/6、9 座，每位本手发牌玩家前注 3。抽水 300 基点，整手上限 18。抽水触发、基数、取整、分摊、保险、余筹与其他奖惩保留未知。鱿鱼仅登记头像右上粉标和桌面左上计数，初始数量和经济规则保留未知。阶段 0 的建议输出为 `null`。

## 审计重跑

```powershell
python -m poker_ai_pro audit poker_backup_20261130_205045.zip poker_source.db poker.sqlite poker_complete.sqlite poker_rebuilt.sqlite |
  Set-Content -Encoding utf8 poker_ai_pro_reports/stage0_audit.json
```

如取得独立原始上传档案，可追加 `--original-zip 路径`。命令退出码反映本次输入的结构审计结果。JSON 单独给出数据审计及逐手规则核实状态，两项目前均为 `incomplete`。`poker_backup_*.zip` 会检查四个约定数据库成员。归档检查成员路径、大小、重复、链接和 CRC，SQLite 仅复制到随机临时目录中的受控文件名。SQLite 以只读方式运行 `integrity_check`、schema 与计数 SQL，并在前后比对 SHA-256。发现 WAL、SHM 或回滚日志时，请使用关闭后的独立数据库副本。

已生成 `poker_ai_pro_reports/stage0_audit.json`。备份的 1,349 个成员通过归档检查。备份中 4 库和当前项目中 4 库均通过 SQLite 完整性检查，哈希前后相同。源库玩家按 `COUNT(DISTINCT player_name)`，规范化库按 `players` 表行数。文件路径、哈希、实际 SQL、schema、计数及备份清单已列出的缺失项都在报告中。规格引用的原始上传 ZIP 未在工作区、`/mnt/data` 对应路径、桌面或下载目录找到。历史备注只作为后续逐手核实的线索。

## 旧项目盘点及版本差异

- `启动德州助手.bat` 和 `poker_assistant.py` 是原实时入口。现有回放入口为 `poker_assistant.py --replay` 和 `replay_turn_probe.py`。原 H5 版使用 MSS 和 OpenCV，固定版式与这次 900×1600 帧合同分开。
- `table_reader.py`、`assistant_board_templates/`、`assistant_name_templates/`、`assistant_squid_templates/`、`assistant_digit_templates.npz` 和根目录的参考图是后续视觉校准线索。这轮独立包未调用这些识别模板。
- `poker_source.db` 是原始来源。 `poker.sqlite`、`poker_complete.sqlite`、`poker_rebuilt.sqlite` 分别用于旧系统的导入、完整手牌筛选和规则重建。阶段 0 新增独立代码、配置、合成测试和审计报告。旧入口和旧库没有迁移。

## 离线面板的牌桌读数与身份

常驻区显示本方底牌、公共牌、总底池、剩余鱿鱼和 9 座读数。待确认表示没有可靠读数，冲突和待对账表示证据不一致。Field evidence 中可查原始值、候选、区域、原因和帧编号。玩家栏从本项目的 `poker_ai_pro_history.sqlite` 读取，也可用 `--identity-db` 指定另一份 Poker AI Pro 历史库。

玩家名旁的手数来自 `profile_hands` 中已审核、符合统计口径且完成去重的不同手牌。已知未获发底牌的座位排除。昵称和别名精确匹配才自动关联。模糊结果仅在纠正窗口作为候选。确认数据库没有该人后，用「确认为新对手」显示 0 手。「仅本座确认」和「撤销纠正」只编辑当前座位身份。换桌、空座或区分出不同头像后解除。昵称和头像都被遮挡时暂停使用该身份。证据帧即使在候选建议到期后也可查看，手动纠正会重新计算当前暂停帧。

「保存为已确认别名」需要输入已核实的原始昵称，用独立确认写入所选历史库，并在审核日志保留原始识别、候选、桌号、座位和证据帧。若别名已属另一个玩家档案，面板拒绝合并。普通查看及临时纠正只读历史库。归档和身份库必须是不同文件。

### 实际使用的画像样本

「本次参考」只显示实际参与计算的 VPIP 或 PFR 机会数。没有与源文件及帧绑定的场景时，面板可以展示历史手数，参考样本列为空。场景可选以下字段，分组盲注及玩法应与场景相同。各分支标签必须由场景作者按该统计事件的真实含义分类，牌面胜负本身不能作为 VPIP 或 PFR 事件。默认至少 20 个机会。只有已核实身份且存在同分组画像时才校准分支权重。

```json
{
  "history_calibration": {
    "seat": 2,
    "sb": 3,
    "bb": 6,
    "mode": "classic_squid",
    "metric": "vpip",
    "minimum_opportunities": 20,
    "candidates": {
      "call": {"opponent_voluntarily_invested": "yes", "opponent_did_not_voluntarily_invest": "no"}
    }
  }
}
```

在 Windows 图形桌面运行以下命令，包含实际 Tk 窗口的纠正、撤销、换人、别名保存与建议重算验收。测试的别名只写入临时库。

```powershell
$env:POKER_TEST_TK = '1'
python -m unittest discover -s tests
$r = 'C:/Users/Administrator/Desktop/111/poker_recorder/sessions'
python -m poker_ai_pro.offline_review "$r/20261201_232726/video.mp4" --layout h5-831 --replay-cues --content-rect 0 0 834 1478 --start 1145 --step 5 --benchmark 4
```

### 决策使用的读数

「牌桌读数」、证据和候选排序共用同一帧的计算快照。低置信度但已选定的数值会以「可疑」显示，排序旁按实际使用字段标注「基于当前读数」。单独的下注数字候选需要与可见底池或同手已核实账本对账才能选用。尚未选定的值标为「冲突」。缺少必需下注时同时列出跟注金额缺项。原读数、候选、使用的值和证据保留在 Field evidence。

如果新的本街金额能与同帧底池和已校验的行动路线对账，计算会更新本街下注和跟注成本。历史街账目仍须成立。鱿鱼会影响候选结算时，所绑定的场景需要提供 `squid_context`，例如 `{"squid.remaining": 2, "squid.seat.2": "present"}`，并给出各分支的奖惩假设。读数和假设冲突时列出具体字段。净 EV 需要对应帧的动作账本和权益分支。只有桌面金额时，面板会列出缺少的判断依据。

`--scenario` 继续支持单帧文件。同一源录像也可用 `{"source_sha256":"…","frames":{"120":{…},"165":{…}}}` 绑定多帧，每项包含现有单帧场景字段，帧编号和源哈希从外层确定。换帧、换手或手动纠正身份会清除旧排序，再用当前快照计算。

```powershell
$env:POKER_TEST_TK = '1'
python -m unittest discover -s tests
python -m poker_ai_pro.offline_review --demo --benchmark 4
```

### 连续回放和逐手保存

本地 H5 录像选择 `--layout h5-831` 后默认连续处理。点「暂停」或「Next frame」可停在一帧，`--paused` 以逐帧模式开场。逐帧处理速度依机器识别速度而定。后台顺序写入避免让 SQLite 提交成为下一帧计算的前置条件。保存结果独立显示在面板底部。原项目历史库用于查询身份，默认新录像写入独立的 `poker_ai_pro_replay.sqlite`。可指定 `--archive-db`，也可用 `--no-archive` 只看读数。基准测试只有显式指定归档路径才写入。

当本方可行动时，面板可从已对账的桌面金额计算当前跟注成本。各座金额无法对账，但当前蓝色跟注按钮能读到金额时，面板会单独显示按钮读数。两者都有且数值不一致时显示冲突。按钮读数不证明可赢底池或权益。净 EV 仍通过已绑定的行动和权益情景计算。

检测到收池或素材中断后，已确认部分自动归档。缺动作、结算或身份验证时记「待定」。完整手牌的行动、派彩与玩家座次通过核对后记「完整」，回放库的 VPIP/PFR 查询才纳入合格机会。记录已存在时，重复回放跳过。补齐清单与源录像哈希、桌号、庄位、帧窗、牌面和底池核对，通过后原编号转完整，并保留原待定原因和证据。

```powershell
$r = 'C:/Users/Administrator/Desktop/111/poker_recorder/sessions'
python -m poker_ai_pro.offline_review "$r/20261202_000443/video.mp4" --layout h5-831 --content-rect 0 0 834 1478
$db = 'poker_ai_pro_replay.sqlite'
python -m poker_ai_pro.history --db $db evidence 1
python -m poker_ai_pro.history --db $db complete-replay 1 'poker_ai_pro_reports/history_232726_review.json' --identity-db poker_ai_pro_history.sqlite
python -m poker_ai_pro.history --db $db profiles
$env:POKER_TEST_TK = '1'
python -m unittest discover -s tests
```

第二个手牌补齐命令的示例适用于与该清单匹配的 232726 回放记录。实际操作先检查档案编号和证据，再选择对应清单。回放库和既有历史库分开统计，可分别查询。

### 录像结算和条件画像

H5 离线回放保留各座行动文字、可对账的筹码变化和结算帧。完整行动和两张独立到账证据可以确认赢家、退款及扑克派彩。座次身份或玩法不明时，账目保存为待审，暂不计入玩家画像。提供与录像哈希、动作和派彩相符的复核清单时，可用清单内的座次完成入库。可核实的鱿鱼结算另记。

```powershell
$r = "$env:USERPROFILE/Desktop/111/poker_recorder/sessions"
$video = "$r/20261202_000443/video.mp4"
$db = Join-Path $env:TEMP ("poker-replay-" + [guid]::NewGuid() + ".sqlite")
$sha = (Get-FileHash -LiteralPath $video -Algorithm SHA256).Hash.ToLowerInvariant()
python -m poker_ai_pro.offline_review $video --layout h5-831 --content-rect 0 0 834 1478 --step 2 --archive-db $db --review-manifest poker_ai_pro_reports/history_000443_review.json --review-sha256 $sha
python -m poker_ai_pro.history --db $db summary
python -m poker_ai_pro.history --db poker_ai_pro_history.sqlite profiles --player "混炸69"
```

画像列出先跟入后面对首次加注、大盲未先跟入而面对首次加注的弃牌次数和机会数。绑定到明确回放帧的离线场景可通过 `range_history` 提供 `sb`、`bb`、`mode` 和 UTC `decision_utc`。分支与已确认的行动情境一致、同组至少有 12 次符合时间条件的机会时，离线计算才使用这项频率，并显示实际参考的样本数。已有未核实结束时间的旧档可用于描述性统计。实时建议维持关闭。
