"""Reconstruct the recalled-episode scores from the fielded VT1 action labels."""
from typing import List, Optional, Dict, Any

import pandas as pd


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

        [user_col, day_col, actions_str]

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

        rows.append(
            {
                user_col: uid,
                day_col: day_value,
                "actions_str": actions_str,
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
                    c = count_adjacent_ante_then_cons(acts, rr["ante"], rr["cons"])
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


def build_survey_rule_count(
    df: pd.DataFrame,
    rules_path: str,
    user_col: str = "UserId",
    action_cols: Optional[List[str]] = None,
    n_rules: int = 10,
) -> pd.DataFrame:
    """
    问卷版规则计数流程：

      1) 使用 build_survey_seq_df 将 Act1..Act10 转成 seq_encode 风格；
      2) 用 _rule_count_core 进行规则匹配；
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
    rules_path: str,
    user_col: str = "UserId",
    n_rules: int = 10,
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
    means = pivot.mean(axis=0)
    stds = pivot.std(axis=0, ddof=0).replace(0, 1.0)
    feats = (pivot - means) / stds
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
