"""Display grades for already generated decisions. Never authorize a move."""

LABELS = {"formal":"A · 精确策略", "robust":"B · 情景一致", "simulation":"C · 模拟估计", "conservative":"C · 保守建议",
          "hint":"C · 条件提示", "unknown":"D · 等待核实"}
COLORS = {"A":"#065F46", "B":"#145C82", "C":"#884512", "D":"#525A68"}


def classify(decision):
    """Return a fresh JSON-safe audit row, without changing decision semantics."""
    row = decision if isinstance(decision,dict) else {}
    def mapping(key):
        value = row.get(key)
        return value if isinstance(value,dict) else {}
    source, status = row.get("source"), row.get("status")
    actions = row.get("actions")
    scenario = mapping("scenario211")
    kind = "unknown"
    if status=="ready" and isinstance(actions,(tuple,list)) and actions and all(
            isinstance(a,dict) and a.get("action") for a in actions):
        if (source=="formal" and row.get("level")=="A" and row.get("method")=="verified_solver"
                and row.get("exact_bundle")=="matched" and mapping("theory81").get("kind")=="exact"):
            kind = "formal"
        elif (source=="conservative" and mapping("proof231").get("action")=="CHECK"
              and mapping("proof231").get("cost")==0
              and actions==[dict(action=mapping("proof231")["action"],amount=0)]):
            kind="conservative"
        elif source in ("estimate","simulation") and mapping("verify81").get("status")=="verified":
            kind = "simulation"
            if (row.get("kind")=="robust" and row.get("level")=="B" and all(
                    scenario.get(field) is True for field in ("complete","verified","unanimous","significant"))):
                kind = "robust"
    elif (status=="hint" and row.get("kind")=="conditional" and source=="simulation"
          and actions==[] and isinstance(scenario.get("cases"),(tuple,list)) and scenario["cases"]):
        kind = "hint"
    label = LABELS[kind]
    return dict(grade=label[0], kind=kind, label=label, ready=kind in ("formal","robust","simulation","conservative"))


def show(widget, grade):
    if widget is None or widget.cget("text") == grade["label"]:
        return False
    widget.configure(text=grade["label"],foreground=COLORS[grade["grade"]])
    return True

MODEL_NOTE = "主界面 A 至 D 表示建议等级。下方原始记录中的 B 受限矩阵、C 条件 EV 估算表示计算方法。"


def display_text(text):
    """Present the numerical method separately from the decision grade."""
    if not isinstance(text,str):
        return text
    return text.replace("B 受限矩阵","受限矩阵模型").replace("C 条件 EV 估算","条件 EV 模型")
