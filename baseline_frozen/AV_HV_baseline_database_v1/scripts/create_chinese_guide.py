from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "Database_and_Results_Guide_CN.docx"

BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
INK = "222222"
MUTED = "666666"
HEADER_FILL = "E8EEF5"
NOTE_FILL = "F4F6F9"
GRID = "B7C4D2"


def set_run_font(run, *, size=11, bold=False, italic=False, colour=INK, latin="Calibri", east_asia="Noto Sans CJK SC"):
    run.font.name = latin
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor.from_string(colour)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east_asia)


def set_style_font(style, *, size, colour=INK, bold=False, latin="Calibri", east_asia="Noto Sans CJK SC"):
    style.font.name = latin
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(colour)
    rpr = style._element.get_or_add_rPr()
    rpr.rFonts.set(qn("w:ascii"), latin)
    rpr.rFonts.set(qn("w:hAnsi"), latin)
    rpr.rFonts.set(qn("w:eastAsia"), east_asia)


def shade_paragraph(paragraph, fill):
    ppr = paragraph._p.get_or_add_pPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    ppr.append(shading)


def set_cell_shading(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = tcpr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tcpr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, bottom=80, start=120, end=120):
    tcpr = cell._tc.get_or_add_tcPr()
    tc_mar = tcpr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tcpr.append(tc_mar)
    for name, value in (("top", top), ("bottom", bottom), ("start", start), ("end", end)):
        node = tc_mar.find(qn(f"w:{name}"))
        if node is None:
            node = OxmlElement(f"w:{name}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths_dxa):
    total = sum(widths_dxa)
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    tblpr = table._tbl.tblPr
    tblw = tblpr.find(qn("w:tblW"))
    if tblw is None:
        tblw = OxmlElement("w:tblW")
        tblpr.append(tblw)
    tblw.set(qn("w:w"), str(total))
    tblw.set(qn("w:type"), "dxa")
    tblind = tblpr.find(qn("w:tblInd"))
    if tblind is None:
        tblind = OxmlElement("w:tblInd")
        tblpr.append(tblind)
    tblind.set(qn("w:w"), "120")
    tblind.set(qn("w:type"), "dxa")
    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths_dxa:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)
    for row in table.rows:
        for index, cell in enumerate(row.cells):
            cell.width = Inches(widths_dxa[index] / 1440)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcw = cell._tc.get_or_add_tcPr().find(qn("w:tcW"))
            if tcw is None:
                tcw = OxmlElement("w:tcW")
                cell._tc.get_or_add_tcPr().append(tcw)
            tcw.set(qn("w:w"), str(widths_dxa[index]))
            tcw.set(qn("w:type"), "dxa")
            set_cell_margins(cell)


def set_repeat_table_header(row):
    trpr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    trpr.append(header)


def add_page_field(paragraph):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend((begin, instr, separate, text, end))
    set_run_font(run, size=9, colour=MUTED)


def add_body(doc, text, *, bold_prefix=None):
    paragraph = doc.add_paragraph()
    if bold_prefix and text.startswith(bold_prefix):
        first = paragraph.add_run(bold_prefix)
        set_run_font(first, bold=True)
        rest = paragraph.add_run(text[len(bold_prefix):])
        set_run_font(rest)
    else:
        set_run_font(paragraph.add_run(text))
    return paragraph


def add_bullet(doc, text):
    paragraph = doc.add_paragraph(style="List Bullet")
    paragraph.paragraph_format.left_indent = Inches(0.375)
    paragraph.paragraph_format.first_line_indent = Inches(-0.188)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.line_spacing = 1.25
    set_run_font(paragraph.add_run(text))
    return paragraph


def add_number(doc, text):
    paragraph = doc.add_paragraph(style="List Number")
    paragraph.paragraph_format.left_indent = Inches(0.375)
    paragraph.paragraph_format.first_line_indent = Inches(-0.188)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.line_spacing = 1.25
    set_run_font(paragraph.add_run(text))
    return paragraph


def add_code(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.left_indent = Inches(0.18)
    paragraph.paragraph_format.right_indent = Inches(0.18)
    paragraph.paragraph_format.space_before = Pt(3)
    paragraph.paragraph_format.space_after = Pt(7)
    paragraph.paragraph_format.line_spacing = 1.1
    shade_paragraph(paragraph, "F2F4F7")
    run = paragraph.add_run(text)
    set_run_font(run, size=9, latin="Consolas", east_asia="Noto Sans CJK SC")
    return paragraph


def add_note(doc, label, text):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.left_indent = Inches(0.12)
    paragraph.paragraph_format.right_indent = Inches(0.12)
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(8)
    shade_paragraph(paragraph, NOTE_FILL)
    first = paragraph.add_run(label + "：")
    set_run_font(first, bold=True, colour=DARK_BLUE)
    set_run_font(paragraph.add_run(text))
    return paragraph


def add_table(doc, headers, rows, widths_dxa):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        set_cell_shading(cell, HEADER_FILL)
        paragraph = cell.paragraphs[0]
        paragraph.paragraph_format.space_after = Pt(0)
        set_run_font(paragraph.add_run(header), size=9.5, bold=True, colour=DARK_BLUE)
    set_repeat_table_header(table.rows[0])
    for values in rows:
        row = table.add_row()
        trpr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        trpr.append(cant_split)
        cells = row.cells
        for index, value in enumerate(values):
            paragraph = cells[index].paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            set_run_font(paragraph.add_run(str(value)), size=9.3)
    set_table_geometry(table, widths_dxa)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def configure_document(doc):
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    normal = doc.styles["Normal"]
    set_style_font(normal, size=11)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    tokens = {
        "Heading 1": (16, BLUE, 18, 10),
        "Heading 2": (13, BLUE, 14, 7),
        "Heading 3": (12, DARK_BLUE, 10, 5),
    }
    for name, (size, colour, before, after) in tokens.items():
        style = doc.styles[name]
        set_style_font(style, size=size, colour=colour, bold=True)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.LEFT
    header.paragraph_format.space_after = Pt(0)
    set_run_font(
        header.add_run("AV-HV BASELINE DATABASE | PRIVATE WORKING GUIDE"),
        size=8.5,
        colour=MUTED,
    )
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.paragraph_format.space_before = Pt(0)
    set_run_font(footer.add_run("Seed 2026 | Page "), size=9, colour=MUTED)
    add_page_field(footer)


def build_document():
    doc = Document()
    configure_document(doc)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    title.paragraph_format.space_before = Pt(24)
    title.paragraph_format.space_after = Pt(7)
    set_run_font(title.add_run("AV-HV 仿真数据库与结果分析操作指南"), size=25, bold=True, colour=DARK_BLUE)
    subtitle = doc.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(18)
    set_run_font(
        subtitle.add_run("CI / OL / FB / BU 四条件 · 54,000 次冻结基准实验"),
        size=13,
        colour=MUTED,
    )
    meta = doc.add_paragraph()
    meta.paragraph_format.space_after = Pt(24)
    set_run_font(meta.add_run("版本 1.1  |  Master seed 2026  |  私人工作指南，不作为论文附件提交"), size=9.5, colour=MUTED)

    add_note(
        doc,
        "先记住",
        "先验证数据库，再生成结果；先报告总体决策分布，再做三个 matched contrasts。BU - FB 是启用单边 belief updating 的总体模型内后果；第一次动作分化后还包含由此产生的轨迹后果。不能把模拟结果解释为真实道路事故率。",
    )

    doc.add_heading("1. 你最终拿到什么", level=1)
    add_body(
        doc,
        "这套交付物不是一张孤立的大表，而是一套可追溯的关系型 CSV 数据库。每个 game instance 都能回到其 LHS 场景、决策序列、belief history、实际轨迹以及候选策略审计记录。",
    )
    add_table(
        doc,
        ["位置", "内容", "主要用途"],
        [
            ("data/baseline", "六张正式科学数据表", "Chapter 5 的全部定量分析"),
            ("metadata", "变量字典、manifest、运行环境", "解释字段与证明可复现性"),
            ("analysis/tables", "十二张分析结果表", "制作正文表格与补充分析"),
            ("analysis/figures", "九组 PNG/PDF 图", "正文或附录图形"),
            ("notebooks", "验证与结果流程 notebook", "逐步检查、探索和复现"),
            ("logs", "pilot、baseline 验收报告", "说明测试和数据库校验已通过"),
        ],
        [2100, 3000, 4260],
    )

    doc.add_heading("2. 第一次使用：按这个顺序做", level=1)
    add_number(doc, "打开 PowerShell，并把当前目录切换到 AV_HV_baseline_database_v1。")
    add_number(doc, "确认 Python 环境可以加载固定版本依赖。")
    add_code(doc, "& '.venv\\Scripts\\python.exe' -m pytest -q")
    add_number(doc, "独立验证 500 个场景与 54,000 个 game instances。")
    add_code(
        doc,
        "& '.venv\\Scripts\\python.exe' scripts\\validate_database.py --data data\\baseline --config config\\frozen_config.json --expected-scenarios 500 --expected-runs 54000",
    )
    add_number(doc, "生成 Chapter 5 所需的十二张结果表、matched contrasts 和九组图。")
    add_code(doc, "& '.venv\\Scripts\\python.exe' scripts\\analyze_baseline.py")
    add_number(doc, "打开 notebooks/01_database_validation.ipynb，确认所有检查为 PASS；再打开 02_results_workflow.ipynb。")
    add_note(doc, "停止条件", "任何关系校验、posterior normalization、主键唯一性或 deterministic reassembly 检查失败时，不要继续写 Results。")

    doc.add_heading("3. 六张科学数据表怎么用", level=1)
    add_table(
        doc,
        ["表", "一行代表什么", "什么时候读"],
        [
            ("scenarios.csv", "一个 LHS 初始场景", "核对输入范围与场景覆盖"),
            ("game_instances.csv", "一个完整条件运行", "绝大多数 Chapter 5 分析从这里开始"),
            ("decisions.csv", "一次可执行决策", "分析 temporary wait、动作切换和触发时刻"),
            ("beliefs.csv", "某 run、epoch、latent state 的 belief", "分析 posterior、entropy 与真状态概率"),
            ("trajectories.csv.gz", "一个 0.1 s 物理状态", "检查 TTC、margin、gap 和轨迹个案"),
            ("policy_pairs.csv.gz", "候选 AV plan 与某 latent state 的 HV best response", "审计 backward induction 与 utility 选择"),
        ],
        [2200, 3300, 3860],
    )
    add_body(doc, "大型压缩表可以直接读取，不需要手动解压：")
    add_code(
        doc,
        "import pandas as pd\nchunks = pd.read_csv('data/baseline/policy_pairs.csv.gz', chunksize=250_000)",
    )
    add_note(doc, "内存建议", "先用 game_instances.csv 完成主结果。只有在需要解释某类行为为什么发生时，再分块读取 trajectories 或 policy_pairs。")

    doc.add_heading("3.1 新增的六张 Results 分析表", level=2)
    add_table(
        doc,
        ["结果表", "回答什么问题", "关键口径"],
        [
            ("hv_response_distribution.csv", "H1/H2/H3 如何随条件、AV/HV profile 与 delay 变化", "保留零支持类别"),
            ("final_action_transitions.csv", "OL→FB、FB→BU、BU→CI 具体如何转移", "总体、边际因素与完整 factorial"),
            ("bu_decision_sequence_patterns.csv", "最终动作之前经历了哪些 A1/A2/A3 序列", "区分 temporary wait 与 final deferral"),
            ("bu_belief_trajectories.csv", "何时学习到 profile/delay，预测误差如何变化", "joint、marginal、entropy、number at risk"),
            ("efficiency_control_summary.csv", "时间、速度变化与 control effort 是否完整报告", "每个指标单独分母，并报告 non-zero rate"),
            ("matched_case_examples.csv", "少量 matched cases 如何解释总体机制", "固定规则自动选取，不人工挑图"),
        ],
        [2600, 3650, 3110],
    )
    add_note(doc, "范围", "这些是对冻结 baseline 的 Results 扩展，不改变 config、原始六张科学数据表或仿真求解逻辑，也不包含 sensitivity/robustness。")

    doc.add_heading("4. 三组 matched contrasts 的因果含义", level=1)
    add_body(
        doc,
        "四个条件不是四个互不相关的组。它们在同一个 scenario_id、av_profile 和 true_latent_state_id 下成对匹配，因此主要比较必须使用完整 matched cell。",
    )
    add_table(
        doc,
        ["Contrast", "隔离的机制", "可以怎么写"],
        [
            ("BU - FB", "单边 belief updating", "两者都有自身 physical-state feedback 和重复求解，仅 BU 更新 posterior"),
            ("FB - OL", "state feedback + repeated re-solving", "两者都冻结 prior，但 OL 在初始时刻冻结完整计划"),
            ("CI - BU", "剩余 information gap", "比较 learned information 与 true-state point mass 的差距"),
        ],
        [1700, 2800, 4860],
    )
    add_code(doc, "matched key = scenario_id + av_profile + true_latent_state_id")
    add_note(doc, "不要混淆", "BU - FB 是启用 posterior revision 的总体模型内后果。第一次动作分化之后，后续 physical state 也可能分化；因此不能把每个后续差异说成纯 posterior 差异。BU 与 OL 的直接差异还同时包含 feedback 和 re-solving。")

    doc.add_heading("5. Chapter 5 建议写作顺序", level=1)
    doc.add_heading("5.1 Experimental output and validation", level=2)
    add_bullet(doc, "说明得到 500 个 LHS scenarios、54,000 个 matched game instances，以及每个条件的平衡样本数。")
    add_bullet(doc, "报告 Appendix C 自动测试、关系型检查和两次 pilot 字节一致性。")
    add_bullet(doc, "只说明数据是模型生成的受控实验输出，不称其为真实道路观测数据。")

    doc.add_heading("5.2 Decision and follower-response outcomes", level=2)
    add_bullet(doc, "先用 Figure 1 报告 A1/A2/A3 分布，并按 AV profile 分面。")
    add_bullet(doc, "再用 Figure 5 与 hv_response_distribution.csv 报告 H1/H2/H3；若某一响应为零支持，也要明确写出。")
    add_bullet(doc, "完整表按 information condition、AV profile、true HV profile 和 delay 分层，正文图可以对部分维度取边际。")
    add_bullet(doc, "明确 safety-oriented profile 是否表现为系统性等待；这是结果，不要隐藏。")

    doc.add_heading("5.3 Safety-efficiency-control trade-offs", level=2)
    add_bullet(doc, "分别报告 completion、final deferral、margin violation、critical TTC 和 conflict。")
    add_bullet(doc, "连续指标只在物理上有定义的样本中汇总，并写明 denominator。")
    add_bullet(doc, "把 control effort 称为平顺性/控制代价 proxy，不要把它扩大解释为完整乘坐舒适度。")

    doc.add_heading("5.4 Policy transitions and complete sequences", level=2)
    add_bullet(doc, "用 Figure 6 报告 OL→FB、FB→BU 和 BU→CI 的 3×3 final-action transition matrices。")
    add_bullet(doc, "用 final_action_transitions.csv 说明稀少变化集中在哪些 AV/HV/delay cells。")
    add_bullet(doc, "用 bu_decision_sequence_patterns.csv 区分 A3→A3→A1、重复 A2、六次等待和最终 deferral，不能只看 final_av_action。")

    doc.add_heading("5.5 Belief learning and prediction", level=2)
    add_bullet(doc, "主对比是 BU - FB，不是 BU 与所有条件的泛化比较。")
    add_bullet(doc, "Figure 7 同时报告 true joint state、true profile marginal、true delay marginal、entropy 与 number at risk。")
    add_bullet(doc, "同时报告 epoch-level prediction error 和 any-run error；反馈条件预测次数更多，二者不能直接互换。")
    add_bullet(doc, "如果 posterior 明显改善但动作很少改变，应写成 learning value 与 decision value 的分离，而不是把结果视为失败。")

    doc.add_heading("5.6 Efficiency and control outcomes", level=2)
    add_bullet(doc, "Figure 8 与 efficiency_control_summary.csv 补齐 initiation、completion、waiting、temporary waits、AV speed change 和 AV/HV effort。")
    add_bullet(doc, "conditional timing 指标无 eligible runs 时图中留空，不可当作 0；以表中的 denominator 为准。")
    add_bullet(doc, "control effort 同时报告 non-zero rate，避免总体 median=0 掩盖主动控制样本。")

    doc.add_heading("5.7 Matched case examples and heterogeneity", level=2)
    add_bullet(doc, "Figure 9 的三个 cases 由固定规则选取：相同序列下的学习、BU 避免 FB violation、FB 改变 OL policy。")
    add_bullet(doc, "每个 case 展示 initial gap/closing speed、完整 action sequence、HV response、rear/required gap 和 true-state posterior。")
    add_bullet(doc, "案例只解释已在 aggregate table 中计数的机制，不替代总体结果，也不代表真实道路案例。")
    add_bullet(doc, "按 AV profile、true HV profile 和 nominal delay 分层时，优先概括稳定模式，不逐格堆砌。")

    doc.add_heading("6. 指标与分母规则", level=1)
    add_table(
        doc,
        ["指标", "适用样本", "空值/零值规则"],
        [
            ("merge_completed", "全部 runs", "二元 0/1"),
            ("min_margin_m / min_gap_m", "存在 exposure 的 runs", "无 exposure 时为空"),
            ("min_ttc_s", "exposure、gap>0 且 closing speed>0", "无 closing exposure 时为空"),
            ("critical_ttc", "全部 runs", "无定义 TTC 时事件值为 0"),
            ("prediction_error_any", "存在 prediction opportunity 的 runs", "按 run 记录至少一次错误，分母单独报告"),
            ("epoch prediction error", "全部已执行 prediction epochs", "按 epoch 计算，必须与 any-run 分开"),
            ("initiation / waiting time", "实际 initiated runs", "final deferral 时为空，不填 0"),
            ("completion time", "completed runs", "无完成时为空"),
            ("terminal posterior", "全部 runs", "CI=1；OL/FB 为冻结 prior；BU 为更新后 posterior"),
        ],
        [2200, 3500, 3660],
    )
    add_body(doc, "变量的正式定义、单位、允许值和缺失规则以 metadata/dictionary.csv 为准。")

    doc.add_heading("7. 论文中不能这样写", level=1)
    add_bullet(doc, "不能写“BU 降低了真实事故率”；数据库只支持该模型与参数范围内的受控比较。")
    add_bullet(doc, "不能把 correlation 或条件均值差写成普遍因果效应；只有预定义的 matched contrast 有明确机制解释。")
    add_bullet(doc, "不能因为 A3 占比高就删除等待结果、重调权重或只展示成功换道样本。")
    add_bullet(doc, "不能在看到 baseline 后再改变阈值、tie order 或 normalisation bounds，并仍称其为同一冻结实验。")
    add_bullet(doc, "不能用无 exposure 样本的空 TTC 当作 0 秒；这会把不存在的 closing exposure 错算成危险事件。")

    doc.add_heading("8. 常见问题", level=1)
    doc.add_heading("Q1. 为什么 A3 可能很多？", level=3)
    add_body(doc, "A3 是完整的最终等待策略，不是缺失值。posterior-safe threshold、AV safety weight 和当前 gap 条件都可能使等待成为最优选择。应按 profile 和 condition 报告，而不是在数据处理中删除。")
    doc.add_heading("Q2. 为什么 BU posterior 变了，动作却没变？", level=3)
    add_body(doc, "posterior 的变化只有在跨越 candidate ranking 或 A2 posterior-safe trigger 边界时才改变动作。信息改善但决策不变，是合理且有解释价值的结果。")
    doc.add_heading("Q3. 两个 gzip 表为什么保留？", level=3)
    add_body(doc, "trajectories 提供实际物理状态审计；policy_pairs 提供所有 AV candidate 与 latent-state-specific HV best response 的审计。它们不是主分析表，但能回答审稿人对机制和复现性的追问。")
    doc.add_heading("Q4. 如何确认文件没有被改过？", level=3)
    add_body(doc, "查看 metadata/manifest.json，并重新计算 file_sha256。对于 gzip 表，content_sha256 对应规范化未压缩 CSV，file_sha256 对应实际交付文件。")

    doc.add_heading("9. 写 Results 前的最终检查清单", level=1)
    for item in (
        "测试套件全部通过；",
        "数据库 validator 总状态为 PASS；",
        "scenarios=500，game instances=54,000；",
        "CI/OL/FB/BU 每个条件的样本数相等；",
        "三个动作均有 support，并如实报告 dominance；",
        "matched_contrasts.csv 不包含 p-value；",
        "H1/H2/H3 零支持类别没有被静默删除；",
        "epoch-level 与 any-run prediction error 分开报告；",
        "belief trajectory 附带每个 epoch 的 number at risk；",
        "conditional timing 和 exposure-dependent 指标使用正确 denominator；",
        "matched cases 由脚本固定规则选取；",
        "正文清楚区分 simulated model outcomes 与 real-world evidence；",
        "BU - FB 被作为 belief updating 的主识别对比；",
        "图表数值能回溯到 analysis/tables 和 manifest。",
    ):
        add_bullet(doc, item)

    doc.add_heading("10. 最短操作路径", level=1)
    add_code(
        doc,
        "# 1. Verify\n& '.venv\\Scripts\\python.exe' -m pytest -q\n\n# 2. Validate database\n& '.venv\\Scripts\\python.exe' scripts\\validate_database.py --data data\\baseline --config config\\frozen_config.json --expected-scenarios 500 --expected-runs 54000\n\n# 3. Generate Chapter 5 outputs\n& '.venv\\Scripts\\python.exe' scripts\\analyze_baseline.py\n\n# 4. Open notebooks\n& '.venv\\Scripts\\python.exe' -m jupyter lab",
    )
    add_note(doc, "推荐", "先使用 analysis/tables 中已经生成的表写结果，再用 notebook 做追问式探索。这样更容易保持分析口径与冻结方案一致。")

    doc.core_properties.title = "AV-HV 仿真数据库与结果分析操作指南"
    doc.core_properties.subject = "CI/OL/FB/BU 54,000-run baseline database workflow"
    doc.core_properties.author = ""
    doc.core_properties.comments = "Private working guide; not intended as a submitted dissertation appendix."
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build_document()
