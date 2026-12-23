from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# 0. 常量：动作编码与问卷动作标签映射
# ------------------------------------------------------------

ACTION_ID: Dict[str, int] = {
    "Login": 1,
    "PVE": 2,
    "PVP": 3,
    "Trade": 4,
    "FriendMake": 5,
    "GuildJoin": 3,
    "SkillChange": 7,
    "Levelup": 8,
    "AchievementMake": 9,
    "QuestComplete": 10,
    "Logout": 11,
}

# 问卷中的行为标签 -> 内部动作 token（与二手日志保持一致）
ACTION_LABEL_MAP: Dict[str, List[str]] = {
    "PVE": ["PVE"],
    "PVP": ["PVP"],
    "交易、拍卖、摆摊": ["Trade"],
    "升级": ["Levelup"],
    "完成成就": ["AchievementMake"],
    # “社交互动 + 公会活动”在日志里对应 FriendMake 和 GuildJoin 两类行为
    "社交互动(聊天、加好友等) 加入工会、参加工会活动": ["FriendMake", "GuildJoin"],
    "(跳过)": [],  # 跳过不记为行为
}

# 7 点量表中文锚点 -> 数值
LIKERT_TEXT_MAP: Dict[str, int] = {
    "非常不清晰": 1,
    "非常清晰": 7,
    "非常不满意": 1,
    "非常满意": 7,
    "非常不愿意": 1,
    "非常不原意": 1,  # 打字错误也映射到 1
    "非常愿意": 7,
    "一般": 4,
}


# ------------------------------------------------------------
# 函数 1）读取问卷数据，并重命名
# ------------------------------------------------------------

def load_and_rename_survey(
    path: str = "main-test/labelled.xlsx"
) -> pd.DataFrame:
    """
    读取问卷 Excel，并将列名重命名为短的驼峰式英文名。
    同时把关键的 7 点量表变量转成 1..7 的数值。

    返回：
        df: 已重命名、部分变量数值化的 DataFrame
    """
    raw = pd.read_excel(path)

    rename_map = {
        "序号": "UserId",
        "提交答卷时间": "SubmitTime",
        "所用时间": "Duration",
        "来源": "Source",
        "来源详情": "SourceDetail",
        "来自IP": "IpRegion",
        "总分": "TotalScore",
        "1、你最近一次玩MMORPG超过30分钟是哪一天？": "LastPlayDate",
        "2、哪个MMORPG游戏？": "GameTitle",
        "3、这次游玩是什么时间开始的？": "PlayStart",
        "4、这次游玩是什么时间结束的？": "PlayEnd",
        "5、这次游玩中，您是在哪里进行的？": "PlayLocation",
        "6、这次游玩中，您主要是和谁一起玩或互动？": "PlayPartner",
        "7、请按照时间顺序回忆：在这一次游戏中，依次做过哪些行为（可自行添加行，顺序尽可能真实）—1(主要行为)": "Act1",
        "7、2(主要行为)": "Act2",
        "7、3(主要行为)": "Act3",
        "7、4(主要行为)": "Act4",
        "7、5(主要行为)": "Act5",
        "7、6(主要行为)": "Act6",
        "7、7(主要行为)": "Act7",
        "7、8(主要行为)": "Act8",
        "7、9(主要行为)": "Act9",
        "7、10(主要行为)": "Act10",
        "8、您对上述经历的记忆清晰度如何？": "MemoryClarity",
        "9、在这个游戏中，请问以下因素多大程度重要（1=非常不重要；4=一般；7=非常重要；请有所区分，切勿填写相同分值）：—个人实力": "A1Strength",
        "9、独当一面": "A2Independence",
        "9、行动效率": "A3Efficiency",
        "9、对人友好": "C1Friendliness",
        "9、乐于助人": "C2Helpfulness",
        "9、社交联系": "C3Connection",
        "10、在这个游戏中，您多大程度关注个人或他人感受？": "SelfOtherFocus",
        "11、您未来一周还会继续游玩这个游戏的意愿：": "Engage",
        "12、在此游戏中，是否愿意充值消费？": "Purchase",
    }

    df = raw.rename(columns=rename_map).copy()

    # 把 7 点量表中的文字锚点映射为数值
    def _to_7pt_numeric(series: pd.Series) -> pd.Series:
        def _map_one(x: Any) -> float:
            if pd.isna(x):
                return np.nan
            if isinstance(x, (int, float)) and not isinstance(x, bool):
                return float(x)
            s = str(x).strip()
            if s in LIKERT_TEXT_MAP:
                return float(LIKERT_TEXT_MAP[s])
            try:
                return float(s)
            except Exception:
                return np.nan

        return series.apply(_map_one)

    # 转换 MemoryClarity / SelfOtherFocus / Engage / Purchase
    for col in ["MemoryClarity", "SelfOtherFocus", "Engage", "Purchase"]:
        if col in df.columns:
            df[col] = _to_7pt_numeric(df[col])

    # A/C 6 个题目强制转数值
    for col in [
        "A1Strength",
        "A2Independence",
        "A3Efficiency",
        "C1Friendliness",
        "C2Helpfulness",
        "C3Connection",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# ------------------------------------------------------------
# 函数 2）标记是否为 MMORPG / MORPG
# ------------------------------------------------------------

def flag_mmorpg(
    df: pd.DataFrame,
    game_col: str = "GameTitle",
    title_en_col: str = "GameTitleEn",
    flag_col: str = "IsMMORPG",
) -> pd.DataFrame:
    """
    在数据中新增两列：
      - flag_col : 1 表示填写的是主流 MMORPG/MORPG；0 表示不是或无法确认
      - title_en_col : 对应游戏的英文名（未知则为 None）

    白名单根据你这份问卷中出现的游戏名定制。
    """

    # (英文名, [匹配模式])
    mmorpg_groups: List[Tuple[str, List[str]]] = [
        ("World of Warcraft", ["魔兽世界", "魔獸世界", "《魔兽世界》", "魔兽"]),
        ("Justice Online", ["逆水寒", "n逆水寒"]),
        ("Genshin Impact", ["原神", "元神"]),
        ("Dragon Nest", ["龙之谷", "龍之谷", "龙之谷2", "龙之谷2：进化"]),
        ("Fantasy Westward Journey", ["梦幻西游"]),
        ("Westward Journey Online II", ["大话西游"]),
        ("JX3 Online", ["剑网三", "剑网3", "剑网 3"]),
        ("Guild Wars 2", ["激战2"]),
        ("Forsaken World", ["神魔大陆"]),
        ("Perfect World Online", ["完美世界"]),
        ("Lost Ark", ["失落的方舟", "命运方舟"]),
        ("LifeAfter", ["明日之后"]),
        ("Tower of Fantasy", ["幻塔", "《幻塔》"]),
        ("Moonlight Blade", ["天涯明月刀", "天涯明月刀手游"]),
        ("Blade and Soul", ["剑灵"]),
        ("Tian Long Ba Bu Online", ["天龙八部"]),
        ("Yi Meng Jianghu", ["一梦江湖"]),
        ("Hot-Blooded Jianghu", ["热血江湖"]),
        ("Wulin Waizhuan Online", ["武林外传"]),
        ("Wen Dao", ["问道"]),
        ("Legend of Mir", ["热血传奇"]),
        ("World Eternal Online", ["永恒世界"]),
        ("Phantasy Star Online", ["梦幻之星"]),
        ("Magic Domain Online", ["魔域"]),
        ("Star Fate", ["星辰奇缘"]),
        ("Final Fantasy XIV Online", ["最终幻想14", "最终幻想", "ff14"]),
        ("MMORPG-RBM", ["MMORPG-RBM"]),
    ]

    # 非具体游戏的填法
    invalid_terms = {"", "无", "忘了", "不记得了", "记不清", "不知道", "手游", "手机游戏"}

    def classify_game(name: Any) -> Tuple[int, Optional[str]]:
        if pd.isna(name):
            return 0, None
        s_raw = str(name).strip()
        if not s_raw or s_raw in invalid_terms:
            return 0, None
        if len(s_raw) <= 1:
            return 0, None

        low = s_raw.lower()

        # 特判：遇见逆水寒（恋爱向、非 MMORPG）
        if "遇见逆水寒" in s_raw:
            return 0, None

        for en_title, patterns in mmorpg_groups:
            for p in patterns:
                if p.lower() in low:
                    return 1, en_title

        return 0, None

    flags: List[int] = []
    titles_en: List[Optional[str]] = []

    for val in df[game_col]:
        f, t = classify_game(val)
        flags.append(f)
        titles_en.append(t)

    out = df.copy()
    out[flag_col] = flags
    out[title_en_col] = titles_en
    return out


# ------------------------------------------------------------
# 函数 3）计算量表版本的 Agentic / Communal
# ------------------------------------------------------------

def compute_ac_from_scale(
    df: pd.DataFrame,
    agentic_col: str = "Agentic",
    communal_col: str = "Communal",
) -> pd.DataFrame:
    """
    用 6 个重要性题目计算 Agentic / Communal：

      Agentic = mean(A1Strength, A2Independence, A3Efficiency)
      Communal = mean(C1Friendliness, C2Helpfulness, C3Connection)
    """
    ac_df = df.copy()

    a_items = ["A1Strength", "A2Independence", "A3Efficiency"]
    c_items = ["C1Friendliness", "C2Helpfulness", "C3Connection"]

    for col in a_items + c_items:
        if col in ac_df.columns:
            ac_df[col] = pd.to_numeric(ac_df[col], errors="coerce")

    ac_df[agentic_col] = ac_df[a_items].mean(axis=1)
    ac_df[communal_col] = ac_df[c_items].mean(axis=1)

    return ac_df


# ------------------------------------------------------------
# 函数 4）预处理问卷行为序列，生成 seq_encode 风格输入
# ------------------------------------------------------------
def build_survey_seq_df(
    df: pd.DataFrame,
    user_col: str = "UserId",
    action_cols: Optional[List[str]] = None,
    day_col: str = "Day",
    day_value: Any = "survey",
    add_friend: bool = True,
    partner_col: str = "PlayerPartner",
) -> pd.DataFrame:
    """
    将问卷中的行为题 Act1..Act10 转换为类似 seq_encode.csv 的格式：

        [user_col, day_col, actions_str, actions_code_str]

    更新：
      1) 在每个用户的行为序列开头强制插入一个 Login 行为，
         以便与二手日志的登录开局结构保持一致。
      2) 若 add_friend=True 且该用户的 PlayerPartner 表明是与线上/线下朋友一起玩，
         则在 Login 之后额外插入一个 FriendMake（即序列为：Login FriendMake ...）。

    问卷没有天和 session 概念，这里视为每个用户在一个虚拟 Day 下的一条序列。
    """
    if action_cols is None:
        action_cols = [f"Act{i}" for i in range(1, 11)]

    rows: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        uid = row.get(user_col)

        # 先收集问卷映射出的行为
        acts: List[str] = []
        for col in action_cols:
            if col not in row.index:
                continue
            val = row[col]
            if pd.isna(val):
                continue
            label = str(val).strip()
            mapped = ACTION_LABEL_MAP.get(label, [])
            acts.extend(mapped)

        # 1) 序列开头必有 Login
        seq_list: List[str] = ["Login"]

        # 2) 若需要，根据伙伴信息在 Login 后插入 FriendMake
        if add_friend and partner_col in row.index:
            partner_val = row.get(partner_col)
            if isinstance(partner_val, str):
                txt = partner_val.strip()
            else:
                txt = str(partner_val).strip() if not pd.isna(partner_val) else ""

            # 简单判定：包含“朋友”视为与线上/线下朋友一起玩
            if txt and (("朋友" in txt) | ("工会" in txt)):
                seq_list.append("FriendMake")

        # 3) 追加用户回忆的行为序列
        seq_list.extend(acts)

        # 文本序列
        actions_str = " ".join(seq_list)

        # 编码为 Dragon Nest 日志风格的 code 串
        codes: List[str] = []
        for a in seq_list:
            aid = ACTION_ID.get(a)
            if aid is None:
                continue
            codes.append(str(aid))
            codes.append("-1")
        if codes:
            codes.append("-2")
        actions_code_str = " ".join(codes) if codes else ""

        rows.append(
            {
                user_col: uid,
                day_col: day_value,
                "actions_str": actions_str,
                "actions_code_str": actions_code_str,
            }
        )

    seq_df = pd.DataFrame(rows)
    return seq_df


# ------------------------------------------------------------
# 5）规则计数核心逻辑（日志 / 问卷共用）
# ------------------------------------------------------------

def _parse_tokens(cell: Any) -> List[str]:
    if isinstance(cell, (list, tuple)):
        return [str(x).strip() for x in cell if str(x).strip() != ""]
    return [x.strip() for x in str(cell).split(",") if x.strip() != ""]


def count_adjacent_nonoverlap(seq_list: List[str], pat_list: List[str]) -> int:
    """
    仅匹配 antecedent 相邻子串（非重叠）。
    """
    if not pat_list or not seq_list:
        return 0
    m, n = len(pat_list), len(seq_list)
    if m == 1:
        target = pat_list[0]
        return sum(1 for a in seq_list if a == target)
    cnt, i = 0, 0
    while i <= n - m:
        if seq_list[i : i + m] == pat_list:
            cnt += 1
            i += m
        else:
            i += 1
    return cnt


def count_adjacent_ante_then_cons(
    seq_list: List[str], ante_list: List[str], cons_list: Optional[List[str]]
) -> int:
    """
    匹配 [antecedent + consequent] 整段相邻子串（非重叠）。
    """
    cons_list = cons_list or []
    if not ante_list or not seq_list:
        return 0
    L = len(ante_list) + len(cons_list)
    if L == 0:
        return 0
    n = len(seq_list)
    cnt, i = 0, 0
    while i <= n - L:
        if (
            seq_list[i : i + len(ante_list)] == ante_list
            and (len(cons_list) == 0 or seq_list[i + len(ante_list) : i + L] == cons_list)
        ):
            cnt += 1
            i += L
        else:
            i += 1
    return cnt


def _rule_count_core(
    seq: pd.DataFrame,
    rules_path: str,
    cid_col: str = "characterid",
    day_col: str = "day",
    sess_col: str = "session_id",
    n_rules: int = 10,
    adjacent_require_cons: bool = True,
) -> pd.DataFrame:
    """
    核心规则计数函数，对一个包含 actions_str 的 DataFrame 进行计数。

    seq 需至少包含：[cid_col, day_col, 'actions_str']，可选 sess_col。
    rules_path 指向 rules.xlsx，需包含列：antecedent, consequent, sup, conf。
    """
    if "actions_str" not in seq.columns:
        raise ValueError("Input sequence DataFrame must contain column 'actions_str'")

    has_session = sess_col in seq.columns
    need_cols = [cid_col, day_col, "actions_str"] + ([sess_col] if has_session else [])
    miss = [c for c in need_cols if c not in seq.columns]
    if miss:
        raise ValueError(f"Sequence DataFrame missing required columns: {miss}")

    seq = seq[need_cols].copy()
    seq[cid_col] = seq[cid_col].astype(str)

    # 无 session 时，按 [用户, 日] 聚合，并置 session_id = 0
    if not has_session:
        seq = (
            seq.groupby([cid_col, day_col], as_index=False)["actions_str"]
            .agg(lambda s: " ".join([x for x in s.astype(str) if x]))
        )
        seq[sess_col] = 0

    # 拆分动作
    seq["acts"] = seq["actions_str"].fillna("").str.split()

    # 读取规则
    rules = (pd.read_csv(rules_path) if str(rules_path).endswith('.csv') else pd.read_excel(rules_path)).copy()
    rules["sup"] = pd.to_numeric(rules.get("sup", pd.NA), errors="coerce")
    rules["conf"] = pd.to_numeric(rules.get("conf", pd.NA), errors="coerce")

    if not {"consequent", "antecedent"}.issubset(rules.columns):
        raise ValueError("rules.xlsx must contain 'consequent' and 'antecedent' columns")

    rules = rules.dropna(subset=["consequent", "antecedent", "sup", "conf"]).copy()

    rules["ante_list"] = rules["antecedent"].apply(_parse_tokens)
    rules["cons_list"] = rules["consequent"].apply(_parse_tokens)
    rules["cons_str"] = rules["consequent"].astype(str)

    # 每个 consequent 取 sup 降序前 n_rules
    rules_top = (
        rules.sort_values(["consequent", "sup"], ascending=[True, False])
        .groupby("consequent", as_index=False, group_keys=False)
        .head(n_rules)
        .reset_index(drop=True)
    )

    rules_by_cons: Dict[str, List[Dict[str, Any]]] = {}
    for _, r in rules_top.iterrows():
        rules_by_cons.setdefault(r["cons_str"], []).append(
            {
                "ante": r["ante_list"],
                "cons": r["cons_list"],
                "conf": float(r["conf"]),
            }
        )

    out_rows: List[Dict[str, Any]] = []

    for rec in seq[[cid_col, day_col, sess_col, "acts"]].to_dict("records"):
        acts = rec["acts"]
        for cons_key, rule_list in rules_by_cons.items():
            wsum = 0.0
            for rr in rule_list:
                # 自反规则（Action -> Action 且两端 token 完全相同）
                if (
                    len(rr["ante"]) == 1
                    and len(rr["cons"]) == 1
                    and rr["ante"][0] == rr["cons"][0]
                ):
                    token = rr["ante"][0]
                    c = sum(1 for a in acts if a == token)
                else:
                    if adjacent_require_cons:
                        c = count_adjacent_ante_then_cons(acts, rr["ante"], rr["cons"])
                    else:
                        c = count_adjacent_nonoverlap(acts, rr["ante"])
                if c:
                    wsum += c * rr["conf"]

            out_rows.append(
                {
                    cid_col: rec[cid_col],
                    day_col: rec[day_col],
                    sess_col: rec[sess_col],
                    "rule_id": 0,  # 已按 consequent 聚合
                    "consequent": cons_key,
                    "count": wsum,
                }
            )

    result = pd.DataFrame(out_rows)
    return result


# ------------------------------------------------------------
# 原始日志版接口（与你之前的 build_session_rule_count 对应）
# ------------------------------------------------------------

def build_session_rule_count(
    in_dir: str = "process/2025",
    seq_csv: str = "seq_encode.csv",
    rules_xlsx: str = "rules.xlsx",
    out_csv: str = "session_rule_count.csv",
    cid_col: str = "characterid",
    day_col: str = "day",
    sess_col: str = "session_id",
    n_rules: int = 10,
    adjacent_require_cons: bool = True,
) -> pd.DataFrame:
    """
    日志版（原始）规则计数接口，保持你之前二手数据分析的用法。

    输出列：[cid_col, day_col, sess_col, rule_id(恒0), consequent, count]
    """
    base = Path(in_dir)
    seq_path = base / seq_csv
    rules_path = base / rules_xlsx

    seq = pd.read_csv(seq_path)

    result = _rule_count_core(
        seq=seq,
        rules_path=str(rules_path),
        cid_col=cid_col,
        day_col=day_col,
        sess_col=sess_col,
        n_rules=n_rules,
        adjacent_require_cons=adjacent_require_cons,
    )

    out_path = base / out_csv
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)
    return result


# ------------------------------------------------------------
# 函数 5）问卷版：按用户汇总的规则计数
# ------------------------------------------------------------

def build_survey_rule_count(
    df: pd.DataFrame,
    rules_path: str = "main-test/rules.xlsx",
    user_col: str = "UserId",
    action_cols: Optional[List[str]] = None,
    n_rules: int = 10,
    adjacent_require_cons: bool = True,
) -> pd.DataFrame:
    """
    问卷版规则计数流程：

      1) 使用 build_survey_seq_df 将 Act1..Act10 转成 seq_encode 风格；
      2) 用 _rule_count_core 进行规则匹配（两端匹配建议 adjacent_require_cons=True）；
      3) 按用户和 consequent 聚合，返回用户级别的规则权重特征。

    返回：
        DataFrame: [UserId, consequent, count]
    """
    seq_df = build_survey_seq_df(
        df=df,
        user_col=user_col,
        action_cols=action_cols,
        day_col="Day",
        day_value="survey",
    )

    result = _rule_count_core(
        seq=seq_df,
        rules_path=rules_path,
        cid_col=user_col,
        day_col="Day",
        sess_col="session_id",
        n_rules=n_rules,
        adjacent_require_cons=adjacent_require_cons,
    )

    user_rule = (
        result.groupby([user_col, "consequent"], as_index=False)["count"].sum()
    )
    return user_rule


# ------------------------------------------------------------
# PCA loadings: 行为版 Agentic / Communal
# （根据你提供的结果固定）
# ------------------------------------------------------------

PCA_LOAD_AGENTIC = {
    "AchievementMake": 0.5775245471238876,
    "FriendMake":     -0.020515379754164176,
    "GuildJoin":      -0.0048325303524167675,
    "Levelup":        0.6086353699676879,
    "PVE":            0.5436765120341139,
}

PCA_LOAD_COMMUNAL = {
    "AchievementMake": 0.06623535903554334,
    "FriendMake":      0.7128497503298814,
    "GuildJoin":       0.6957013882470375,
    "Levelup":        -0.054028575126779055,
    "PVE":             0.023207803191492626,
}


# ------------------------------------------------------------
# 根据 PCA loading 计算每个用户的行为版 A/C
# ------------------------------------------------------------

def compute_ac_from_pca_behavior(
    df: pd.DataFrame,
    user_col: str = "UserId",
    rules_path: str = "main-test/rules.xlsx",
    n_rules: int = 10,
    adjacent_require_cons: bool = True,
    standardize: bool = True,
    out_agentic_col: str = "AgenticBeh",
    out_communal_col: str = "CommunalBeh",
) -> pd.DataFrame:
    """
    基于【规则匹配计数】的行为版 Agentic / Communal 测量（与 MCMC 测量逻辑一致）：

    步骤：
      1) 调用 build_survey_rule_count，按用户统计行为序列与 rules 的匹配次数（加权计数）：
           count = Σ(匹配次数 × conf)，对每个 consequent 聚合；
      2) 从 rule-count 中抽取 5 个行为维度：
           AchievementMake, FriendMake, GuildJoin, Levelup, PVE；
      3) 在样本内对这 5 个计数做标准化（可选）；
      4) 用 PCA loadings 做线性组合，得到：
           - out_agentic_col  —— 行为版 Agentic
           - out_communal_col —— 行为版 Communal
    """
    # 1) 问卷版 rules 计数：每个用户 × consequent 的加权 count
    user_rule = build_survey_rule_count(
        df=df,
        rules_path=rules_path,
        user_col=user_col,
        action_cols=None,                 # 默认 Act1..Act10
        n_rules=n_rules,
        adjacent_require_cons=adjacent_require_cons,
    )
    # 确保 ID 用字符串表示（与 _rule_count_core 内部保持一致）
    user_rule[user_col] = user_rule[user_col].astype(str)

    # 2) pivot 成宽表：行=用户，列=consequent（PVE、FriendMake 等）
    pivot = (
        user_rule
        .pivot(index=user_col, columns="consequent", values="count")
        .fillna(0.0)
    )

    # 需要的 5 个维度，与 PCA loading 完全对应
    actions = ["AchievementMake", "FriendMake", "GuildJoin", "Levelup", "PVE"]
    for a in actions:
        if a not in pivot.columns:
            pivot[a] = 0.0
    pivot = pivot[actions].astype(float)  # 确保列顺序和类型正确

    # 3) 标准化（与日志端 PCA 的使用方式对齐）
    if standardize:
        means = pivot.mean(axis=0)
        stds = pivot.std(axis=0, ddof=0)
        stds = stds.replace(0, 1.0)   # 防止除以 0
        feats = (pivot - means) / stds
    else:
        feats = pivot

    # 4) PCA loadings 线性组合
    def _linear_score(row: pd.Series, load_dict: Dict[str, float]) -> float:
        return float(sum(row[a] * load_dict[a] for a in actions))

    pivot[out_agentic_col] = feats.apply(
        lambda r: _linear_score(r, PCA_LOAD_AGENTIC),
        axis=1,
    )
    pivot[out_communal_col] = feats.apply(
        lambda r: _linear_score(r, PCA_LOAD_COMMUNAL),
        axis=1,
    )

    # 5) 合并回原问卷数据（按 user_col）
    out = df.copy()
    # 同样把问卷里的 ID 也转为字符串，以保证类型一致
    out[user_col] = out[user_col].astype(str)

    out = out.merge(
        pivot[[out_agentic_col, out_communal_col]],
        left_on=user_col,
        right_index=True,
        how="left",
    )
    return out

# ------------------------------------------------------------
# 问卷 & 序列 A/C 的二值化（与 MCMC 逻辑一致）
# ------------------------------------------------------------

# ------------------------------------------------------------
# 问卷数据中：A/C 的其他衍生测量（连续 + 二值化）
# ------------------------------------------------------------
