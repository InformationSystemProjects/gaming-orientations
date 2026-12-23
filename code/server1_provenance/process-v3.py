# save as sample_and_fetch_sequences.py
import subprocess
import re
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pandas as pd
import numpy as np
import pandas as pd
import pyodbc
from pathlib import Path

pd.set_option('display.max_colwidth', 2560)
pd.set_option('display.max_columns', 100)
IGNORED_ACTIONS = []

# 定义编码映射
ACTION_ID = {
    "Login": 1,
    "PVE": 2,
    "PVP": 3,
    "Trade": 4,
    "FriendMake": 5,
    "GuildJoin": 6,  # V3: unique code; PVP remains 3 (nonfocal antecedent allowed)
    "SkillChange": 7,
    "Levelup": 8,
    "AchievementMake": 9,
    "QuestComplete": 10,
    "Logout": 11
}

# [ACTION_ID.pop(i) for i in IGNORED_ACTIONS]
# A duplicate code silently contaminates all TNS rules involving that action.
if len(set(ACTION_ID.values())) != len(ACTION_ID):
    raise ValueError("ACTION_ID must map every action to a unique SPMF code")
DEFAULT_ID2ACTION = {v: k for k, v in ACTION_ID.items()}
DATEF = 'dateFriend'
PATH_PROCESS = "process/2025"
ID_PATH = PATH_PROCESS + "/selected_id.csv"

pd.set_option('display.max_colwidth', 1920)
pd.set_option('display.max_columns', 10)

CID = 'characterid'
NSIZE = 10000
fill_quantile = 0.2

def fetch_table(
        table: str = "sequence_1101_clean",
        database: str = "Snda11_3m",
        server: str = "localhost",
        driver: str = "ODBC Driver 18 for SQL Server",
        auth: str = "windows",  # "windows" or "sql"
        username: str = "",
        password: str = "",
        top=None,  # optionally limit rows
        columns=None  # optionally select specific columns
) -> pd.DataFrame:
    """
    From local SQL Server, load a table into a pandas DataFrame.

    Example:
        df = fetch_table()  # loads Snda11_3m.dbo.sequence_1101_clean
    """
    # Build connection string
    if auth.lower() == "windows":
        conn_str = (
            f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};"
            "Trusted_Connection=yes;TrustServerCertificate=yes;"
        )
    else:
        conn_str = (
            f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};"
            f"UID={username};PWD={password};TrustServerCertificate=yes;"
        )
    # Columns and TOP clause
    col_expr = "*"
    if columns:
        # minimal sanitization: wrap identifiers in brackets
        col_expr = ", ".join(f"[{c}]" for c in columns)
    top_expr = f"TOP ({int(top)}) " if top else ""
    # Assume default schema dbo; edit if needed
    query = f"SELECT {top_expr}{col_expr} FROM dbo.[{table}]"
    with pyodbc.connect(conn_str) as conn:
        return pd.read_sql(query, conn)


def sample_and_fetch_sequences(
        server="localhost",
        database="Snda11_3m",
        table="sequence_1101_clean",
        driver="ODBC Driver 18 for SQL Server",  # 可根据环境改为 "ODBC Driver 17 for SQL Server"
        auth="windows",  # "windows" 或 "sql"
        username="",
        password="",
        out_dir="process/2025"
):
    """
    更新后的逻辑（不改变函数名/输入/输出文件名/返回值结构）：
      - 不再从本地文件读取/筛选 ID，不做任何基于 ID 的样本筛选。
      - 直接从 SQL 中提取 2011 年内且 actiontype <> 'FatigueChange' 的全量记录。
      - selected_id.csv 为上述明细中出现过的所有 characterid。
      - 明细保存为 sequence.csv。
    返回：
      seq_df: DataFrame，2011 年内（排除 FatigueChange）的全量明细
      id_selected: DataFrame，仅一列 'characterid'，为出现过的全部 ID（升序）
    """
    # ---- 连接串 ----
    if auth.lower() == "windows":
        conn_str = (
            f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};"
            "Trusted_Connection=yes;TrustServerCertificate=yes;"
        )
    else:
        conn_str = (
            f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};"
            f"UID={username};PWD={password};TrustServerCertificate=yes;"
        )

    # ---- 输出目录 ----
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # ---- 直接从 SQL 拉取全量（仅做时间与类型过滤）----
    fetch_seq_sql = f"""
    SELECT t.*
    FROM dbo.[{table}] AS t
    WHERE t.actiontype <> 'FatigueChange'
      AND t.starttime >= '2011-01-01'
      AND t.starttime <  '2012-01-01';
    """

    with pyodbc.connect(conn_str) as conn:
        seq_df = pd.read_sql(fetch_seq_sql, conn)

    # ---- 若无数据，仍输出空文件并返回 ----
    if seq_df.empty:
        pd.DataFrame(columns=["characterid"]).to_csv(out_path / "selected_id.csv", index=False)
        seq_df.to_csv(out_path / "sequence.csv", index=False)
        return seq_df, pd.DataFrame(columns=["characterid"])

    # ---- 基本清洗与 ID 列表 ----
    if "characterid" in seq_df.columns:
        seq_df["characterid"] = seq_df["characterid"].astype(str)
    if "starttime" in seq_df.columns:
        seq_df["starttime"] = pd.to_datetime(seq_df["starttime"], errors="coerce")

    id_selected = (
        seq_df[["characterid"]]
        .dropna()
        .drop_duplicates()
        .sort_values("characterid", kind="stable")
        .reset_index(drop=True)
    )

    # ---- 导出 ----
    id_selected.to_csv(out_path / "selected_id.csv", index=False)
    seq_df.to_csv(out_path / "sequence.csv", index=False)

    return seq_df, id_selected


from pathlib import Path
import pandas as pd
import numpy as np

def build_user_day_action_counts_and_pca(
    in_dir: str = "process/2025",
    in_csv: str = "sequence.csv",              # 你提到的 process/2025/sequence.csv
    out_counts_csv: str = "user_day_action_counts.csv",
    cid_col: str = "characterid",
    time_col: str = "starttime",
    action_col: str = "actiontype",
    # 行为筛选（任选其一或组合）
    actions_map = None,           # 若提供，仅保留其 keys 中的行为；常用：ACTION_ID
    keep_actions  = None,     # 白名单（大小写不敏感）
    exclude_actions  = None,  # 黑名单（大小写不敏感）
    case_insensitive: bool = True,
    presence_instead_of_count: bool = False,   # True=改为0/1出现标记；False=计数
    # 可选：直接做 PCA（将调用你已有的 run_pca_on_user_day_counts）
    do_pca: bool = True,
    pca_out_csv: str = "user_day_pca.csv",
    n_components: int = 2,
    method: str = "pca",                       # 'pca'/'pca_varimax'/'pca_quartimax'/'fa'/'fa_varimax'/'fa_quartimax'
    random_state: int = 42,
    cons_include=None,                         # 传给 PCA：白名单列
    cons_regex=None,                           # 传给 PCA：正则
    cons_exclude=None,                         # 传给 PCA：黑名单
    pca_case_insensitive: bool = True
):
    """
    从原始序列数据(一行一条行为记录)生成【用户-天 × 行为】计数表，并可选直接做 PCA。

    输出：
      - {in_dir}/{out_counts_csv}：列 [characterid, day, <每个行为列>]
      - 若 do_pca=True：调用外部函数 run_pca_on_user_day_counts 生成 PCA 结果与载荷
    返回：
      - counts_df，以及（若 do_pca）(df_pca, loadings, er)
    """
    base = Path(in_dir)
    df = pd.read_csv(base / in_csv)

    # 预处理
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df["day"] = df[time_col].dt.date
    df[cid_col] = df[cid_col].astype(str)

    # 行为标准化（大小写不敏感时统一小写比较，但保留原值输出）
    acts = df[action_col].astype(str)
    if case_insensitive:
        acts_ci = acts.str.casefold()
        keep_set = None
        excl_set = None
        if actions_map is not None:
            keep_set = {str(k).casefold() for k in actions_map.keys()}
        if keep_actions is not None:
            ks = {str(k).casefold() for k in keep_actions}
            keep_set = ks if keep_set is None else (keep_set & ks)
        if exclude_actions is not None:
            excl_set = {str(k).casefold() for k in exclude_actions}

        if keep_set is not None:
            df = df[acts_ci.isin(keep_set)].copy()
            acts_ci = df[action_col].astype(str).str.casefold()
        if excl_set is not None:
            df = df[~acts_ci.isin(excl_set)].copy()
    else:
        if actions_map is not None:
            df = df[df[action_col].isin(list(actions_map.keys()))].copy()
        if keep_actions is not None:
            df = df[df[action_col].isin(keep_actions)].copy()
        if exclude_actions is not None:
            df = df[~df[action_col].isin(exclude_actions)].copy()

    # 若过滤后为空，直接返回空
    if df.empty:
        counts_df = pd.DataFrame(columns=[cid_col, "day"])
        counts_df.to_csv(base / out_counts_csv, index=False)
        return counts_df, (None, None, None) if do_pca else counts_df

    # 计数或出现标记
    grp = df.groupby([cid_col, "day", action_col]).size().rename("cnt").reset_index()
    if presence_instead_of_count:
        grp["cnt"] = 1  # 出现即1

    counts_df = (
        grp.pivot_table(index=[cid_col, "day"], columns=action_col, values="cnt",
                        aggfunc="sum", fill_value=0)
           .reset_index()
    )

    # 列顺序：主键在前，行为按字母排序；如提供 actions_map，则按其 key 顺序（更稳定）
    key_cols = [cid_col, "day"]
    action_cols = [c for c in counts_df.columns if c not in key_cols]
    if actions_map is not None:
        order = [k for k in actions_map.keys() if k in action_cols]
        # 加上其它未在映射中的列
        order += [c for c in action_cols if c not in order]
        action_cols = order
    else:
        action_cols = sorted(action_cols)

    counts_df = counts_df[key_cols + action_cols]

    # 保存
    counts_df.to_csv(base / out_counts_csv, index=False)

    # 可选：直接做 PCA（依赖你已定义的 run_pca_on_user_day_counts）
    if do_pca:
        try:
            df_pca, loadings, er = run_pca_on_user_day_counts(
                in_dir=in_dir,
                in_csv=out_counts_csv,   # 直接用我们刚导出的计数表做输入
                out_csv=pca_out_csv,
                cid_col=cid_col,
                day_col="day",
                n_components=n_components,
                method=method,
                random_state=random_state,
                cons_include=cons_include,
                cons_regex=cons_regex,
                cons_exclude=cons_exclude,
                case_insensitive=pca_case_insensitive
            )
            return counts_df, (df_pca, loadings, er)
        except NameError:
            print("[Warn] 未找到 run_pca_on_user_day_counts；已跳过 PCA。你可先定义该函数后再设 do_pca=True。")
            return counts_df, (None, None, None)

    return counts_df



# def sample_and_fetch_sequences(
#         server: str = "localhost",
#         database: str = "Snda11_3m",
#         table: str = "sequence_1101_clean",
#         driver: str = "ODBC Driver 18 for SQL Server",  # e.g., "ODBC Driver 17 for SQL Server"
#         auth: str = "windows",  # "windows" or "sql"
#         username: str = "",
#         password: str = "",
#         nsample: int = 10_000,
#         out_dir: str = "process/2025"
# ) -> pd.DataFrame:
#     """
#     在 SQL 端完成：
#       1) 过滤 actiontype != 'FatigueChange'
#       2) 限定时间范围为 2011-01-01 至 2011-12-31
#       3) 统计每个 characterid 的行为次数
#       4) 取次数的 5%~95% 分位之间的“中间群体”
#       5) 随机抽样 nsample 个 ID
#       6) 下载抽中的 ID 及对应的（已过滤 FatigueChange）序列
#     """
#     if auth.lower() == "windows":
#         conn_str = (
#             f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};"
#             "Trusted_Connection=yes;TrustServerCertificate=yes;"
#         )
#     else:
#         conn_str = (
#             f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};"
#             f"UID={username};PWD={password};TrustServerCertificate=yes;"
#         )
#
#     create_and_fill_temp = f"""
#     SET NOCOUNT ON;
#
#     IF OBJECT_ID('tempdb..#sample_ids') IS NOT NULL DROP TABLE #sample_ids;
#
#     WITH filtered AS (
#         SELECT characterid, actiontype, starttime
#         FROM dbo.[{table}]
#         WHERE actiontype <> 'FatigueChange'
#           AND starttime >= '2011-01-01'
#           AND starttime < '2012-01-01'
#     ),
#     cnts AS (
#         SELECT characterid, COUNT(*) AS cnt
#         FROM filtered
#         GROUP BY characterid
#     ),
#     ordered AS (
#         SELECT cnt,
#                ROW_NUMBER() OVER (ORDER BY cnt) AS rn,
#                COUNT(*) OVER() AS total
#         FROM cnts
#     ),
#     pct AS (
#         SELECT MIN(CASE WHEN rn >= 0.05 * total THEN cnt END) AS q05,
#                MIN(CASE WHEN rn >= 0.95 * total THEN cnt END) AS q95
#         FROM ordered
#     )
#     SELECT TOP ({int(nsample)})
#            CAST(c.characterid AS NVARCHAR(200)) AS characterid
#     INTO #sample_ids
#     FROM cnts c
#     CROSS JOIN pct p
#     WHERE c.cnt > p.q05 AND c.cnt < p.q95
#     ORDER BY NEWID();
#     """
#
#     select_ids_sql = "SELECT characterid FROM #sample_ids ORDER BY characterid;"
#
#     select_seq_sql = f"""
#     SELECT t.*
#     FROM dbo.[{table}] AS t
#     INNER JOIN #sample_ids s
#         ON CAST(t.characterid AS NVARCHAR(200)) = s.characterid
#     WHERE t.actiontype <> 'FatigueChange'
#       AND t.starttime >= '2011-01-01'
#       AND t.starttime < '2012-01-01';
#     """
#
#     with pyodbc.connect(conn_str, autocommit=True) as conn:
#         with conn.cursor() as cur:
#             cur.execute(create_and_fill_temp)
#
#         id_df = pd.read_sql(select_ids_sql, conn)
#         seq_df = pd.read_sql(select_seq_sql, conn)
#
#     out_path = Path(out_dir)
#     out_path.mkdir(parents=True, exist_ok=True)
#     id_df.to_csv(out_path / "selected_id.csv", index=False)
#     seq_df.to_csv(out_path / "sequence.csv", index=False)
#
#     return seq_df


def fetch_party_size_from_ids(
        server: str = "localhost",
        database: str = "Snda11_3m",
        log_table: str = "dn_stagelog_3m",
        partysize_table: str = "dn_stagelog_3m_partysize",
        driver: str = "ODBC Driver 18 for SQL Server",
        auth: str = "windows",  # "windows" or "sql"
        username: str = "",
        password: str = "",
        ids_df: pd.DataFrame = None,  # 可直接传入包含一列 characterid 的 DataFrame
        ids_csv_path: str = ID_PATH,  # 若未传 ids_df，则从此处读取
        cid_col: str = "characterid",
        out_dir: str = "process/2025"
) -> pd.DataFrame:
    """
    基于已抽样的 CID 集合（selected_id.csv 或传入的 ids_df），
    在 SQL 端筛选 Snda11_3m.dbo.dn_stagelog_3m 中 CID 命中的记录，
    并与 Snda11_3m.dbo.dn_stagelog_3m_partysize 按 (stagestartid, stagestartdate) 左连接，
    仅映射 partysize（其他列不需要），下载到本地并保存为 partySize.csv。
    返回：包含 partysize 的结果 DataFrame
    """
    # 读取 ID 集合
    if ids_df is None:
        ids_df = pd.read_csv(ids_csv_path)
    if cid_col not in ids_df.columns:
        raise ValueError(f"ids_df 中缺少列：{cid_col}")
    ids_series = ids_df[cid_col].dropna().astype(str).drop_duplicates()

    # 连接串
    if auth.lower() == "windows":
        conn_str = (
            f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};"
            "Trusted_Connection=yes;TrustServerCertificate=yes;"
        )
    else:
        conn_str = (
            f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};"
            f"UID={username};PWD={password};TrustServerCertificate=yes;"
        )

    # 在同一会话中创建临时表，批量写入 CID，并执行查询
    create_tmp_sql = """
    IF OBJECT_ID('tempdb..#ids') IS NOT NULL DROP TABLE #ids;
    CREATE TABLE #ids (characterid NVARCHAR(200) NOT NULL);
    """

    # 仅选择需要的 partysize，并做左连接
    query_sql = f"""
    WITH logs AS (
        SELECT l.*
        FROM dbo.[{log_table}] AS l
        INNER JOIN #ids s
            ON CAST(l.characterid AS NVARCHAR(200)) = s.characterid
    ),
    party AS (
        SELECT p.stagestartid, p.stagestartdate, p.partysize
        FROM dbo.[{partysize_table}] AS p
    )
    SELECT l.*, p.partysize
    FROM logs l
    LEFT JOIN party p
      ON l.stagestartid = p.stagestartid
     AND l.stagestartdate = p.stagestartdate;
    """

    with pyodbc.connect(conn_str, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(create_tmp_sql)
            # 高效批量插入 #ids
            cur.fast_executemany = True
            cur.executemany(
                "INSERT INTO #ids (characterid) VALUES (?)",
                [(str(x),) for x in ids_series.tolist()]
            )
        # 读取结果
        df = pd.read_sql(query_sql, conn)

    # 保存
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path / "partySize.csv", index=False)

    return df


def merge_sequence_with_partysize(
        in_dir: str = "process/2025",
        seq_file: str = "sequence.csv",
        party_file: str = "partySize.csv",
        out_file: str = "sequence2.csv",
        cid_col: str = "characterid",
        seq_start_col: str = "starttime",
        party_start_col: str = "stagestartdate",
        pve_label: str = "PVE",
        ignore_actions=IGNORED_ACTIONS,
        split_by_party: bool = False
) -> pd.DataFrame:
    """
    将 sequence.csv 与 partySize.csv 合并以区分 PVE 类型（可选）。
    - 当 split_by_party=True：以 (CID, starttime) = (CID, stagestartdate) 为键，
      将 PVE 重标为 SoloPVE/TeamPVE（partysize>1）。
    - 当 split_by_party=False：保留原 PVE，不读取 partySize.csv。

    输入:
      sequence 包含列：['characterid','starttime','endtime','actiontype','actioncontent', ...]
      partySize 包含列：['characterid','stagestartid','stagestartdate','partysize', ...]
    输出:
      与 sequence 结构相同（仅当 split_by_party=True 且 actiontype==PVE 时可能改写为 SoloPVE/TeamPVE）。
    """
    in_path = Path(in_dir)

    # 读 sequence
    seq = pd.read_csv(in_path / seq_file)
    if cid_col not in seq.columns or seq_start_col not in seq.columns or 'actiontype' not in seq.columns:
        raise ValueError(f"`sequence` 缺少必要列: 需要[{cid_col}, {seq_start_col}, 'actiontype']")

    # 基础清洗
    seq[cid_col] = seq[cid_col].astype(str)
    seq[seq_start_col] = pd.to_datetime(seq[seq_start_col], errors="coerce")

    # 不区分：直接按需求过滤并导出
    if not split_by_party:
        seq2 = seq.copy()
        if ignore_actions:
            seq2 = seq2[~seq2['actiontype'].isin(ignore_actions)]
        # 稳定排序（如有起止时间则更可读）
        if seq_start_col in seq2.columns:
            seq2.sort_values(by=[cid_col, seq_start_col], inplace=True, kind="mergesort")
            seq2.reset_index(drop=True, inplace=True)
        out_path = in_path / out_file
        seq2.to_csv(out_path, index=False)
        return seq2

    # ====== split_by_party=True：以下为原有分支逻辑 ======
    party = pd.read_csv(in_path / party_file)
    if cid_col not in party.columns or party_start_col not in party.columns or 'partysize' not in party.columns:
        raise ValueError(f"`partySize` 缺少必要列: 需要[{cid_col}, {party_start_col}, 'partysize']")

    party[cid_col] = party[cid_col].astype(str)
    party[party_start_col] = pd.to_datetime(party[party_start_col], errors="coerce")

    # 只保留映射需要的列，并去重（避免重复键引入多行）
    party_key = party[[cid_col, party_start_col, "partysize"]].drop_duplicates(
        subset=[cid_col, party_start_col], keep="first"
    )

    # 拆分 PVE 与非 PVE
    is_pve = seq["actiontype"] == pve_label
    seq_pve = seq.loc[is_pve].copy()
    seq_non = seq.loc[~is_pve].copy()

    # 合并获取 partysize
    seq_pve = seq_pve.merge(
        party_key,
        left_on=[cid_col, seq_start_col],
        right_on=[cid_col, party_start_col],
        how="left",
    )

    # 基于 partysize 重标 PVE
    seq_pve["actiontype"] = np.where(
        (seq_pve["partysize"].fillna(1) > 1), "TeamPVE", "SoloPVE"
    )

    # 清理辅助列
    if party_start_col in seq_pve.columns:
        seq_pve.drop(columns=[party_start_col, "partysize"], inplace=True, errors="ignore")

    # 合并还原顺序
    seq2 = pd.concat([seq_non, seq_pve], axis=0, ignore_index=True)

    # 可选过滤与排序
    if ignore_actions:
        seq2 = seq2[~seq2['actiontype'].isin(ignore_actions)]
    if seq_start_col in seq2.columns:
        seq2.sort_values(by=[cid_col, seq_start_col], inplace=True, kind="mergesort")
        seq2.reset_index(drop=True, inplace=True)

    # 导出
    out_path = in_path / out_file
    seq2.to_csv(out_path, index=False)
    return seq2


# save as build_spmf_sequences.py
import pandas as pd
from pathlib import Path
from typing import Dict, Optional


def build_spmf_sequences_daylevel(
        in_dir: str = "process/2025",
        seq2_file: str = "sequence2.csv",
        out_csv: str = "seq_encode.csv",
        out_txt: str = "seq_encode.txt",
        cid_col: str = "characterid",
        start_col: str = "starttime",
        action_id_map: Optional[Dict[str, int]] = ACTION_ID,
) -> pd.DataFrame:
    """
    基于 sequence2.csv，按【用户-天】维度构造 SPMF 输入：
      - 忽略 login/logout（不再作为切分条件，且直接丢弃这两类行为）
      - 对用户在某一天内的行为按时间排序合并为一条序列
      - 编码为 SPMF 风格：动作之间以 `-1` 分隔，序列末尾以 `-2` 结尾
    输出：
      - CSV：列 [characterid, day, actions_str, actions_code_str]
      - TXT：仅包含编码后的序列（每行一条“用户-天”序列）
    返回：上述 CSV 对应的 DataFrame
    """

    in_path = Path(in_dir)
    df = pd.read_csv(in_path / seq2_file)

    # 时间与键
    df[start_col] = pd.to_datetime(df[start_col], errors="coerce")
    df["day"] = df[start_col].dt.date
    df[cid_col] = df[cid_col].astype(str)

    # 仅保留映射内的行为；忽略 login / logout
    drop_set = {"login", "logout"}
    mask_in_map = df["actiontype"].isin(action_id_map.keys())
    mask_not_split = ~df["actiontype"].astype(str).str.casefold().isin(drop_set)
    df = df[mask_in_map & mask_not_split].copy()

    # 排序，保证序列顺序
    df = df.sort_values([cid_col, "day", start_col], kind="mergesort")

    # 聚合到【用户-天】层次
    def _agg_one_day(sub: pd.DataFrame) -> pd.Series:
        acts = sub["actiontype"].tolist()
        actions_str = " ".join(acts)
        codes = [str(action_id_map[a]) for a in acts]
        actions_code_str = (" -1 ".join(codes) + " -1 -2") if codes else ""
        return pd.Series({"actions_str": actions_str, "actions_code_str": actions_code_str})

    grouped = (
        df.groupby([cid_col, "day"], as_index=False)
        .apply(_agg_one_day)
        .reset_index(drop=True)
    )

    # 去掉空序列（极端情况下）
    grouped = grouped[grouped["actions_code_str"].str.len() > 0].copy()

    # 保存 CSV
    out_path_csv = in_path / out_csv
    grouped.to_csv(out_path_csv, index=False)

    # 保存 TXT（每行一条“用户-天”序列）
    out_path_txt = in_path / out_txt
    with open(out_path_txt, "w", encoding="utf-8") as f:
        for line in grouped["actions_code_str"]:
            f.write(f"{line}\n")

    return grouped


def build_spmf_sequences(
        in_dir: str = "process/2025",
        seq2_file: str = "sequence2.csv",
        out_csv: str = "seq_encode.csv",
        out_txt: str = "seq_encode.txt",
        cid_col: str = "characterid",
        start_col: str = "starttime",
        keep_boundaries: str = "login",  # 'none' | 'login' | 'logout' | 'both'
) -> pd.DataFrame:
    """
    基于 sequence2.csv：
      - 按【用户-天】切分；用 Login 作为新会话起点（session_id 在 Login 处自增），
        Logout 不改变 session_id。
      - 参数 keep_boundaries 控制是否在会话序列中保留分割动作：
          'none'  ：Login/Logout 都不保留（仅作为边界）
          'login' ：保留 Login（成为会话首动作），不保留 Logout
          'logout'：保留 Logout（成为会话末动作），不保留 Login
          'both'  ：Login、Logout 均保留
      - 对每个会话输出两列：
          actions_str（空格分隔原动作名）
          actions_code_str（SPMF 编码：动作码以 -1 分隔，末尾加 -2）
      - 另导出仅编码的 .txt，每行一个 session 的编码串。
    返回：包含 [characterid, day, session_id, actions_str, actions_code_str] 的 DataFrame
    """
    keep_boundaries = str(keep_boundaries).lower()
    if keep_boundaries not in {"none", "login", "logout", "both"}:
        raise ValueError("keep_boundaries 必须为 {'none','login','logout','both'}")

    keep_login = keep_boundaries in {"login", "both"}
    keep_logout = keep_boundaries in {"logout", "both"}

    in_path = Path(in_dir)
    df = pd.read_csv(in_path / seq2_file)

    # 只保留映射内的行为
    df = df[df["actiontype"].isin(ACTION_ID.keys())].copy()

    # 时间与键
    df[start_col] = pd.to_datetime(df[start_col], errors="coerce")
    df["day"] = df[start_col].dt.date
    df[cid_col] = df[cid_col].astype(str)

    # 排序，确保会话切分正确
    df = df.sort_values([cid_col, "day", start_col], kind="mergesort")

    # 分割标记
    act_lower = df["actiontype"].astype(str).str.casefold()
    is_login = (act_lower == "login")
    is_logout = (act_lower == "logout")
    is_split = is_login | is_logout

    # 会话ID：仅在 Login 上自增（Logout 不改变 session_id）
    df["session_id"] = is_login.groupby([df[cid_col], df["day"]]).cumsum()

    # 依据参数决定是否保留分割动作
    mask_keep = (~is_split) | (is_login & keep_login) | (is_logout & keep_logout)
    df = df[mask_keep].copy()

    # 会话聚合
    def _agg_one_session(sub: pd.DataFrame) -> pd.Series:
        acts = sub.sort_values(start_col, kind="mergesort")["actiontype"].tolist()
        actions_str = " ".join(acts)
        codes = [str(ACTION_ID[a]) for a in acts]
        actions_code_str = (" -1 ".join(codes) + " -1 -2") if codes else ""
        return pd.Series({"actions_str": actions_str, "actions_code_str": actions_code_str})

    grouped = (
        df.groupby([cid_col, "day", "session_id"], as_index=False)
          .apply(_agg_one_session)
          .reset_index(drop=True)
    )

    # 去掉空会话（极端情况下可能出现）
    grouped = grouped[grouped["actions_code_str"].str.len() > 0].copy()

    # 保存 CSV
    out_path = in_path / out_csv
    grouped.to_csv(out_path, index=False)

    # 保存 TXT（仅编码）
    txt_path = in_path / out_txt
    with open(txt_path, "w", encoding="utf-8") as f:
        for line in grouped["actions_code_str"]:
            f.write(f"{line}\n")

    return grouped
# === 2) 运行 SPMF：Java 调用 ===
def run_spmf(
        spmf_path: str = "spmf.jar",
        method: str = "TNS",
        seq_txt_path: str = "process/2025/seq_encode.txt",
        output_dir: str = "process/2025/spmf_out",
        params: dict = None,
        timeout_sec: int = 0,  # 0 表示不设置超时
) -> subprocess.CompletedProcess:
    """
    调用 SPMF：java -jar spmf.jar run <method> "<input>" "<output>" <params>
    例如 method='TNS' 与 params={'TNS': '100 0.5 2 2 1'}
    输出文件保存在 output_dir 下（SPMF 工具会根据算法生成具体文件名）
    返回：subprocess.CompletedProcess
    """
    if params is None:
        params = {"TNS": "100 0.5 2 2 1"}  # 默认示例参数
    if method not in params:
        raise ValueError(f"params 中缺少方法 {method} 的参数。")

    seq_txt_path = Path(seq_txt_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # SPMF 的 output 需要一个文件路径；一般会被算法覆盖/生成新文件名
    # 这里给一个通用文件名（算法可能会在其基础上添加后缀）
    output_file = out_dir / f"{method}_output.txt"

    cmd = [
              "java",
              "-Xmx128G",
              "-jar",
              str(spmf_path),
              "run",
              method,
              str(seq_txt_path),
              str(output_file),
          ] + params[method].split()

    # 执行
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=None if timeout_sec == 0 else timeout_sec,
            check=False,  # 让调用方检查 returncode
        )
        return completed
    except FileNotFoundError as e:
        raise RuntimeError(
            "未找到 Java 或 spmf.jar。请确认已安装 JRE 并将 spmf.jar 路径设置正确。"
        ) from e


def parse_spmf_rules_to_df(txt_path='process/2025/spmf_out/TNS_output.txt',
                           id2action=None, add_self=True, out_path='process/2025/rules.xlsx') -> pd.DataFrame:
    """
    读取 SPMF 规则文本 -> DataFrame，并在末尾为每个 ACTION_ID 添加一行
    （antecedent 与 consequent 都为自身；sup/conf 置空）。
    解析完成后将结果保存到 'process/2025/rules.xlsx'，并返回 DataFrame。
    """
    id2action = id2action or DEFAULT_ID2ACTION
    pat = re.compile(
        r"^\s*([0-9,\s]+)\s*==>\s*([0-9]+)\s*#SUP:\s*([0-9]+)\s*#CONF:\s*([0-9.]+)",
        re.IGNORECASE
    )

    rows = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            ante_raw, cons_raw, sup_raw, conf_raw = m.groups()

            ante_ids = [int(x) for x in ante_raw.replace(" ", "").split(",") if x != ""]
            ante_names = [id2action.get(i, str(i)) for i in ante_ids]
            antecedent = ",".join(ante_names)

            cons_id = int(cons_raw)
            consequent = id2action.get(cons_id, cons_raw)

            rows.append({
                "antecedent": antecedent,
                "consequent": consequent,
                "sup": int(sup_raw),
                "conf": float(conf_raw),
            })

    df = pd.DataFrame(rows, columns=["antecedent", "consequent", "sup", "conf"])
    df = df[df['sup'] > 30]

    if add_self:
        # 追加每个 ACTION 的自反规则（sup/conf 为空）
        extra = pd.DataFrame(
            [{"antecedent": name, "consequent": name, "sup": int(1e7), "conf": 1}
             for name in ACTION_ID.keys()],
            columns=["antecedent", "consequent", "sup", "conf"]
        )

        df = pd.concat([df, extra], ignore_index=True)

    # 输出到固定目录
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(out_path, index=False)

    return df


# save as build_session_rule_count.py
import pandas as pd
from pathlib import Path
# save as build_session_rule_count.py
import pandas as pd
from pathlib import Path

from pathlib import Path
import pandas as pd
import numpy as np
from collections import Counter

from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np


from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np

from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np


def build_session_rule_count(
        in_dir="process/2025",
        seq_csv="seq_encode.csv",
        rules_xlsx="rules.xlsx",
        out_csv="session_rule_count.csv",
        cid_col="characterid",
        day_col="day",
        sess_col="session_id",
        n_rules=10,
        adjacent_require_cons=True  # True: 需 [antecedent + consequent] 相邻匹配；False: 仅 antecedent 相邻匹配
) -> pd.DataFrame:
    """
    相邻匹配计数 + 自反规则特判：
      - 每个 consequent 取 support 降序前 n_rules；
      - 非自反：
          * adjacent_require_cons=False：计数=序列中“与 antecedent 完全相邻”的非重叠出现次数；
          * adjacent_require_cons=True ：计数=序列中“与 [antecedent + consequent] 完全相邻”的非重叠出现次数；
      - 自反（Action->Action，且两端均为单一且同名的动作）：
          * 直接计为该动作在序列中的出现频数（不做相邻匹配）；
      - 对同一 consequent：count = Σ(匹配次数 × conf)。

    无 session 时自动在【用户-天】聚合并在输出中置 session_id=0。
    输出列：[characterid, day, session_id, rule_id(恒0), consequent, count]
    """

    # ---------- 相邻匹配 ----------
    def count_adjacent_nonoverlap(seq_list, pat_list):
        """仅匹配 antecedent 相邻子串（非重叠）。"""
        if not pat_list or not seq_list:
            return 0
        m, n = len(pat_list), len(seq_list)
        if m == 1:
            t = pat_list[0]
            return sum(1 for a in seq_list if a == t)
        cnt, i = 0, 0
        while i <= n - m:
            if seq_list[i:i+m] == pat_list:
                cnt += 1
                i += m
            else:
                i += 1
        return cnt

    def count_adjacent_ante_then_cons(seq_list, ante_list, cons_list):
        """匹配 [antecedent + consequent] 整段相邻子串（非重叠）。"""
        cons_list = cons_list or []
        if not ante_list or not seq_list:
            return 0
        L = len(ante_list) + len(cons_list)
        if L == 0:
            return 0
        n = len(seq_list)
        cnt, i = 0, 0
        while i <= n - L:
            if (seq_list[i:i+len(ante_list)] == ante_list and
                (len(cons_list) == 0 or seq_list[i+len(ante_list):i+L] == cons_list)):
                cnt += 1
                i += L
            else:
                i += 1
        return cnt

    # ---------- 读取数据 ----------
    base = Path(in_dir)
    seq = pd.read_csv(base / seq_csv)
    rules = pd.read_excel(base / rules_xlsx).copy()

    if "actions_str" not in seq.columns:
        raise ValueError("seq_encode.csv 缺少列 'actions_str'")

    # --- 兼容有/无 session 两种情况 ---
    has_session = sess_col in seq.columns
    need_cols = [cid_col, day_col, "actions_str"] + ([sess_col] if has_session else [])
    miss = [c for c in need_cols if c not in seq.columns]
    if miss:
        raise ValueError(f"seq_encode.csv 缺少必要列: {miss}")

    seq = seq[need_cols].copy()
    seq[cid_col] = seq[cid_col].astype(str)

    if not has_session:
        seq = (
            seq.groupby([cid_col, day_col], as_index=False)["actions_str"]
               .agg(lambda s: " ".join([x for x in s.astype(str) if x]))
        )
        seq[sess_col] = 0

    # 动作拆分
    seq["acts"] = seq["actions_str"].fillna("").str.split()

    # ---------- 规则清洗与 Top-n ----------
    def parse_tokens(cell):
        if isinstance(cell, (list, tuple)):
            return [str(x).strip() for x in cell if str(x).strip() != ""]
        return [x.strip() for x in str(cell).split(",") if x.strip() != ""]

    rules["sup"] = pd.to_numeric(rules.get("sup", pd.NA), errors="coerce")
    rules["conf"] = pd.to_numeric(rules.get("conf", pd.NA), errors="coerce")
    rules = rules.dropna(subset=["consequent", "antecedent", "sup", "conf"]).copy()

    rules["ante_list"] = rules["antecedent"].apply(parse_tokens)
    rules["cons_list"] = rules["consequent"].apply(parse_tokens)   # 支持 consequent 多 token
    rules["cons_str"]  = rules["consequent"].astype(str)          # 用于输出聚合键

    rules_top = (
        rules.sort_values(["consequent", "sup"], ascending=[True, False])
             .groupby("consequent", as_index=False, group_keys=False)
             .head(n_rules)
             .reset_index(drop=True)
    )

    # 按 consequent 分桶
    rules_by_cons = {}
    for _, r in rules_top.iterrows():
        rules_by_cons.setdefault(r["cons_str"], []).append(
            {"ante": r["ante_list"], "cons": r["cons_list"], "conf": float(r["conf"])}
        )

    # ---------- 逐 (session 或 用户-天) × consequent 计数 ----------
    out_rows = []
    for rec in seq[[cid_col, day_col, sess_col, "acts"]].to_dict("records"):
        acts = rec["acts"]
        for cons_key, rule_list in rules_by_cons.items():
            wsum = 0.0
            for rr in rule_list:
                # ---- 自反规则特判：Action->Action（单一且同名） ----
                if len(rr["ante"]) == 1 and len(rr["cons"]) == 1 and rr["ante"][0] == rr["cons"][0]:
                    token = rr["ante"][0]
                    c = sum(1 for a in acts if a == token)  # 直接频数
                else:
                    # ---- 常规相邻匹配 ----
                    if adjacent_require_cons:
                        c = count_adjacent_ante_then_cons(acts, rr["ante"], rr["cons"])
                    else:
                        c = count_adjacent_nonoverlap(acts, rr["ante"])
                if c:
                    wsum += c * rr["conf"]
            out_rows.append({
                cid_col: rec[cid_col],
                day_col: rec[day_col],
                sess_col: rec[sess_col],
                "rule_id": 0,                 # 已按 consequent 聚合
                "consequent": cons_key,
                "count": wsum
            })

    result = pd.DataFrame(out_rows)
    (base / out_csv).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(base / out_csv, index=False)
    return result


# def build_session_rule_count(
#         in_dir="process/2025",
#         seq_csv="seq_encode.csv",
#         rules_xlsx="rules.xlsx",
#         out_csv="session_rule_count.csv",
#         cid_col="characterid",
#         day_col="day",
#         sess_col="session_id",
# ) -> pd.DataFrame:
#     """
#     只按 antecedent 匹配（忽略 consequent 是否出现），并统计每个 session 满足该规则的“非重叠”次数：
#       - 若 antecedent = "PVP,TeamPVE"，而 session 行为为：
#         "PVP TeamPVE PVP TeamPVE" => 计数为 2（无放回，非重叠计数）
#       - 若 antecedent 只有一个动作，则为该动作在该 session 中出现的次数
#     返回并保存 用户-天-session-rule 层次的表，含列：
#       [characterid, day, session_id, rule_id, consequent, count]
#     """
#     base = Path(in_dir)
#     seq = pd.read_csv(base / seq_csv)
#     rules = pd.read_excel(base / rules_xlsx).copy()
#
#     # 规则编号
#     rules["rule_id"] = range(1, len(rules) + 1)
#
#     # 准备 session 行为序列（列表）
#     if "actions_str" not in seq.columns:
#         raise ValueError("seq_encode.csv 缺少列 'actions_str'")
#     seq = seq[[cid_col, day_col, sess_col, "actions_str"]].copy()
#     seq[cid_col] = seq[cid_col].astype(str)
#     seq["acts"] = seq["actions_str"].fillna("").str.split()
#
#     # 解析规则的 antecedent 序列（按逗号定义顺序）
#     def parse_ante(s):
#         return [x.strip() for x in str(s).split(",") if x.strip() != ""]
#
#     rules["ante_list"] = rules["antecedent"].apply(parse_ante)
#     rules["cons_str"] = rules["consequent"].astype(str)
#
#     # 非重叠子序列计数
#     def count_nonoverlap(seq_list, pat_list):
#         if not pat_list or not seq_list:
#             return 0
#         m, n = len(pat_list), len(seq_list)
#         if m == 1:
#             # 单元素更快：直接数出现次数
#             target = pat_list[0]
#             return sum(1 for a in seq_list if a == target)
#         cnt, i = 0, 0
#         last_start = -m  # 不必须，但保留变量清晰
#         while i <= n - m:
#             if seq_list[i:i + m] == pat_list:
#                 cnt += 1
#                 last_start = i
#                 i += m  # 跳过以避免重叠
#             else:
#                 i += 1
#         return cnt
#
#     # 逐规则计算
#     out_rows = []
#     # 为了少拷贝，先拿出关键列为 numpy/object（仍使用纯 Python 循环以保持清晰）
#     sessions = seq[[cid_col, day_col, sess_col, "acts"]].to_dict("records")
#     rules_rec = rules[["rule_id", "ante_list", "cons_str"]].to_dict("records")
#
#     for r in rules_rec:
#         rid = int(r["rule_id"])
#         ante = r["ante_list"]
#         cons = r["cons_str"]
#         for s in sessions:
#             c = count_nonoverlap(s["acts"], ante)
#             out_rows.append({
#                 cid_col: s[cid_col],
#                 day_col: s[day_col],
#                 sess_col: s[sess_col],
#                 "rule_id": rid,
#                 "consequent": cons,
#                 "count": c
#             })
#
#     result = pd.DataFrame(out_rows)
#     result.to_csv(base / out_csv, index=False)
#     return result


def aggregate_rule_counts_by_consequent(
        in_dir="process/2025",
        session_rule_csv="session_rule_count.csv",
        out_csv="user_day_rule_counts.csv",
        cid_col="characterid",
        day_col="day",
):
    """
    将 用户-天-session-rule 层次（含列：characterid, day, session_id, rule_id, consequent, count）
    聚合为 用户-天 层次：每一列是 consequent 行为名，取值为当日满足该 consequent 的规则次数之和。
    例：TeamPVE = 4 表示这个用户在该日所有 sessions 中，所有 consequent=TeamPVE 的规则累计匹配了 4 次。
    """
    base = Path(in_dir)
    df = pd.read_csv(base / session_rule_csv)

    # 仅保留需要的列并聚合
    g = (
        df.groupby([cid_col, day_col, "consequent"], as_index=False)["count"]
        .sum()
        .rename(columns={"count": "total"})
    )

    # 透视到列
    wide = (
        g.pivot_table(
            index=[cid_col, day_col],
            columns="consequent",
            values="total",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )

    # 列名整理：把列索引恢复为普通列名
    if isinstance(wide.columns, pd.MultiIndex):
        wide.columns = [c if isinstance(c, str) else c[-1] for c in wide.columns]

    # 将数值列转为 int（更直观）
    value_cols = [c for c in wide.columns if c not in [cid_col, day_col]]
    wide[value_cols] = wide[value_cols].astype(int)

    # 保存并返回
    out_path = base / out_csv
    wide.to_csv(out_path, index=False)
    return wide


from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, FactorAnalysis


# ---------- 正交旋转：varimax / quartimax ----------
def _orthogonal_rotation(loadings, method="varimax", q=100, tol=1e-6):
    """
    loadings: (n_features, n_components)
    method: 'varimax' (gamma=1.0) or 'quartimax' (gamma=0.0)
    返回：rotated_loadings, R（旋转矩阵）
    """
    if method not in {"varimax", "quartimax"}:
        return loadings, np.eye(loadings.shape[1])

    gamma = 1.0 if method == "varimax" else 0.0
    p, k = loadings.shape
    R = np.eye(k)
    d_old = 0.0
    for _ in range(q):
        L = loadings @ R
        # 依据Kaiser(1958)准则的标准实现
        u, s, vh = np.linalg.svd(
            loadings.T @ (L ** 3 - (gamma / p) * L @ np.diag((L ** 2).sum(axis=0)))
        )
        R = u @ vh
        d = s.sum()
        if d_old != 0 and d - d_old < tol:
            break
        d_old = d
    return loadings @ R, R


from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.preprocessing import StandardScaler

# --------- 旋转工具：varimax / quartimax（正交）---------
def _orthogonal_rotation(loadings: np.ndarray, method: str = "varimax", tol: float = 1e-7, max_iter: int = 500):
    """
    loadings: (n_features, n_components)
    返回: rotated_loadings, R
    """
    if method not in {"varimax", "quartimax"}:
        raise ValueError("rotation method must be {'varimax','quartimax'}")
    L = loadings.copy()
    n_feat, n_comp = L.shape
    R = np.eye(n_comp)
    gamma = 1.0 if method == "varimax" else 0.0  # quartimax 等价于 gamma=0

    d = 0.0
    for _ in range(max_iter):
        # Kaiser normalization（可提升数值稳定性）
        col_norms = np.sqrt((L ** 2).sum(axis=0))
        col_norms[col_norms == 0] = 1.0
        Ln = L / col_norms

        # G = L^T (L.^3 - (gamma/p) * L * diag(sum(L.^2)))
        Lambda = Ln
        tmp = Lambda ** 3 - (gamma / n_feat) * Lambda @ np.diag((Lambda ** 2).sum(axis=0))
        G = L.T @ tmp

        # SVD 求正交更新
        U, s, Vt = np.linalg.svd(G)
        R_new = U @ Vt
        L = (loadings @ R) @ R_new  # 累乘
        R = R @ R_new

        if np.abs(s).sum() - d < tol:
            break
        d = np.abs(s).sum()

    return L, R

# --------- 主函数：支持筛选参与 PCA 的 consequent 行为列 ---------
def run_pca_on_user_day_counts(
        in_dir="process/2025",
        in_csv="user_day_rule_counts.csv",
        out_csv="user_day_pca.csv",
        cid_col="characterid",
        day_col="day",
        n_components=2,
        method="pca",  # 'pca' / 'pca_varimax' / 'pca_quartimax' / 'fa' / 'fa_varimax' / 'fa_quartimax'
        random_state=42,
        # 新增：行为列筛选
        cons_include=None,     # e.g., ['PVE','PVP','Trade']；优先级高于 cons_regex
        cons_regex=None,       # e.g., r'^(PVE|PVP)$' 或 r'^(?!Login|Logout).*'
        cons_exclude=None,     # e.g., ['Login','Logout']
        case_insensitive=True  # 列名匹配是否大小写不敏感
):
    """
    对用户-天维度的行为计数表做降维；允许指定参与 PCA 的 consequent 行为列。

    选择列规则（按顺序生效）：
      1) 基础候选列 = df.columns 去除 {characterid, day}
      2) 若 cons_include 给定（列表），则只保留与其匹配者（支持大小写不敏感）
      3) 否则若 cons_regex 给定（正则），则保留匹配的列（flags=IGNORECASE 由 case_insensitive 控制）
      4) 若 cons_exclude 给定，则从当前集合中剔除匹配的列（支持大小写不敏感）

    输出：
      - df_pca: [characterid, day, PC1..] 保存至 out_csv
      - loadings: 行=变量(value_cols)、列=[PC1..]；保存至 out_csv 同名后缀 *_loadings.csv
      - er: 解释方差比（array, 长度=n_components_eff）
        * PCA-无旋转：sklearn explained_variance_ratio_
        * PCA-旋转：通过旋转后分数的样本方差占总方差计算（总方差=标准化后各变量方差之和）
        * FA/旋转FA：各因子的平方载荷和 / 变量数（标准化条件）
    """
    base = Path(in_dir)
    df = pd.read_csv(base / in_csv)

    # ---- 1) 基础候选列 ----
    all_value_cols = [c for c in df.columns if c not in [cid_col, day_col]]

    # ---- 2/3) include / regex 过滤 ----
    value_cols = all_value_cols
    if cons_include is not None:
        inc = list(cons_include)
        if case_insensitive:
            inc_lower = {s.lower() for s in inc}
            value_cols = [c for c in value_cols if c.lower() in inc_lower]
        else:
            value_cols = [c for c in value_cols if c in inc]
        missing = []
        if case_insensitive:
            # 找出 inc 中未命中的项（用大小写不敏感判断）
            have_lower = {c.lower() for c in value_cols}
            missing = [s for s in inc if s.lower() not in have_lower]
        else:
            missing = [s for s in inc if s not in value_cols]
        if missing:
            print(f"[Warn] 指定的 cons_include 中有列未在数据中找到：{missing}")

    elif cons_regex is not None:
        flags = re.IGNORECASE if case_insensitive else 0
        pat = re.compile(cons_regex, flags=flags)
        sel = [c for c in value_cols if pat.search(c)]
        if not sel:
            raise ValueError(f"cons_regex='{cons_regex}' 未匹配到任何列。可检查大小写/正则是否正确。")
        value_cols = sel

    # ---- 4) exclude 剔除 ----
    if cons_exclude is not None and value_cols:
        exc = list(cons_exclude)
        if case_insensitive:
            exc_lower = {s.lower() for s in exc}
            value_cols = [c for c in value_cols if c.lower() not in exc_lower]
        else:
            value_cols = [c for c in value_cols if c not in exc]

    if not value_cols:
        raise ValueError("用于 PCA 的行为列集合为空。请检查 cons_include/cons_regex/cons_exclude 的组合。")

    X_raw = df[value_cols].copy()

    # 丢弃零方差列，避免分解异常
    var_series = X_raw.var(axis=0, ddof=1).replace(0, np.nan)
    keep_cols = var_series.dropna().index.tolist()
    dropped = sorted(set(value_cols) - set(keep_cols))
    if dropped:
        print(f"[Info] 检测到零方差列（将被忽略）：{dropped}")
    value_cols = keep_cols
    if not value_cols:
        raise ValueError("所有候选列均为零方差，无法进行分解。")

    X = X_raw[value_cols].fillna(0).values

    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_components_eff = min(n_components, X_scaled.shape[1])
    if n_components_eff < n_components:
        print(f"[Warn] 变量数少于 n_components，已将 n_components={n_components_eff}")

    pc_cols = [f"PC{i + 1}" for i in range(n_components_eff)]

    # ------ 方法分支 ------
    if method in {"pca", "pca_varimax", "pca_quartimax"}:
        pca = PCA(n_components=n_components_eff, random_state=random_state)
        scores = pca.fit_transform(X_scaled)  # (n_samples, k)
        comp_matrix = pca.components_.T       # (f, k)

        if method == "pca":
            load_mat = comp_matrix
            er = pca.explained_variance_ratio_
            scores_final = scores
        else:
            true_loadings = comp_matrix * np.sqrt(pca.explained_variance_)  # V * sqrt(lambda)
            rot_method = "varimax" if method == "pca_varimax" else "quartimax"
            rotated_true_loadings, R = _orthogonal_rotation(true_loadings, rot_method)
            # 载荷矩阵保持与未缩放成分同尺度：V_rot = V @ R
            load_mat = comp_matrix @ R
            scores_final = scores @ R
            total_var = np.var(X_scaled, axis=0, ddof=1).sum()
            er = np.var(scores_final, axis=0, ddof=1) / total_var

        loadings = pd.DataFrame(load_mat, index=value_cols, columns=pc_cols)

    elif method in {"fa", "fa_varimax", "fa_quartimax"}:
        fa = FactorAnalysis(n_components=n_components_eff, random_state=random_state)
        scores = fa.fit_transform(X_scaled)  # (n_samples, k)
        load_mat = fa.components_.T          # (f, k)

        if method != "fa":
            rot_method = "varimax" if method == "fa_varimax" else "quartimax"
            load_mat, R = _orthogonal_rotation(load_mat, rot_method)
            scores = scores @ R

        ss_load = (load_mat ** 2).sum(axis=0)
        er = ss_load / X_scaled.shape[1]

        loadings = pd.DataFrame(load_mat, index=value_cols, columns=pc_cols)
        scores_final = scores
    else:
        raise ValueError("method 需为 {'pca','pca_varimax','pca_quartimax','fa','fa_varimax','fa_quartimax'}")

    # 组装降维表
    df_pca = df[[cid_col, day_col]].copy()
    for i, col in enumerate(pc_cols):
        df_pca[col] = scores_final[:, i]

    # 输出
    out_path = base / out_csv
    out_loadings = base / out_csv.replace(".csv", "_loadings.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_pca.to_csv(out_path, index=False)
    loadings.to_csv(out_loadings)

    # 友好提示：列选择结果
    print(f"[OK] PCA 使用的行为列({len(value_cols)}): {value_cols}")

    return df_pca, loadings, np.asarray(er)

#
# def run_pca_on_user_day_counts(
#         in_dir="process/2025",
#         in_csv="user_day_rule_counts.csv",
#         out_csv="user_day_pca.csv",
#         cid_col="characterid",
#         day_col="day"
# ):
#     """
#     对用户-天维度的行为计数表做 PCA，提取两个主成分。
#     输出：
#       - 解释方差比（ER）
#       - 每个变量在 PC1, PC2 上的 loading
#       - 降维后的表 (user_day_pca.csv)，含列 [characterid, day, PC1, PC2]
#     """
#     base = Path(in_dir)
#     df = pd.read_csv(base / in_csv)
#
#     # 提取数值列（排除主键）
#     value_cols = [c for c in df.columns if c not in [cid_col, day_col]]
#     X = df[value_cols].fillna(0).values
#
#     # 标准化
#     X_scaled = StandardScaler().fit_transform(X)
#
#     # PCA
#     pca = PCA(n_components=2, random_state=42)
#     X_pca = pca.fit_transform(X_scaled)
#
#     # 解释方差比
#     er = pca.explained_variance_ratio_
#     print("Explained Variance Ratio (ER):", er)
#     print("Total explained variance:", er.sum())
#
#     # Loading (变量在主成分上的系数)
#     loadings = pd.DataFrame(
#         pca.components_.T,
#         index=value_cols,
#         columns=["PC1", "PC2"]
#     )
#     print("\nLoadings:")
#     print(loadings)
#
#     # 生成降维后的 DataFrame
#     df_pca = df[[cid_col, day_col]].copy()
#     df_pca["PC1"] = X_pca[:, 0]
#     df_pca["PC2"] = X_pca[:, 1]
#
#     # 保存结果
#     out_path = base / 'PCA_loading.csv'
#     df_pca.to_csv(out_path, index=False)
#     loadings.to_csv(out_path)
#     return df_pca, loadings, er


# save as fetch_prize.py
import pandas as pd
import pyodbc
from pathlib import Path

# save as build_daily_purchase.py
import pandas as pd
from pathlib import Path

# save as summarize_daily_purchase.py
import pandas as pd
from pathlib import Path

# 示例：
# df_daily = summarize_daily_purchase()

# save as fetch_player_info.py
import pandas as pd
import pyodbc
from pathlib import Path



# save as fetch_additional_data.py
import pandas as pd
import pyodbc
from pathlib import Path

# 示例：
# df_popid = fetch_sequence_popid()
# df_level = fetch_daily_level()


# 示例：
# df_merged = merge_all_data()

# save as fetch_prize_charid.py
import pandas as pd
import pyodbc
from pathlib import Path


# 示例：
# df_prize_charid = fetch_user_prize_charid()

# save as merge_all_user_data.py
import pandas as pd
from pathlib import Path

# save as fetch_fatigue_daily.py
import pandas as pd
import pyodbc
from pathlib import Path

# save as merge_all_user_data.py
import pandas as pd
from pathlib import Path

# save as compute_teammates_and_merge.py
import pandas as pd
from pathlib import Path


# 使用示例：
# compute_teammates_daily()
# df_merged = merge_user_daily_data()

# save as prepare_balanced_panel.py
import pandas as pd
import numpy as np
from pathlib import Path


def fetch_daily_level_from_db() -> pd.DataFrame:
    """
    利用已经验证成功的 fetch_table，从 daily_level_3m 读出
    characterid, dayiddate, daily_level，并做基本清理。
    """
    df = fetch_table(
        table="daily_level_3m",
        database="Snda11_3m",
        columns=["characterid", "dayiddate", "daily_level"],  # 只取需要的列
    )

    # 统一列名（其实已经一致，这里只是显式写一下）
    df.rename(
        columns={
            "characterid": "characterid",
            "dayiddate": "date",
            "daily_level": "daily_level",
        },
        inplace=True,
    )

    # 转日期，保证和 d20 一致
    df["date"] = pd.to_datetime(df["dayiddate"])

    # 若有重复，按最大等级保留一条（你也可以改成 mean / first）
    df = (
        df.groupby(["characterid", "date"], as_index=False)["daily_level"]
          .max()
    )

    return df

import os
def merge_level_into_d(
    d20_path: str = "process/2025/d_7d.csv",
    out_path: str = "process/2025/dwithLevel20q.csv",
):
    """
    主函数：
      1. 读取 d20
      2. 从数据库读取 daily_level
      3. 按 characterid + dayiddate 左连接
      4. 输出为新的 CSV（dwithLevel20q.csv）
    """
    EXCLUDES = ['PCA1_7dTeam', 'PCA0_7dTeam',
       'PCA1_Bi_7dTeam', 'PCA0_Bi_7dTeam', 'PCA_BiC_7dTeam',
       'raw_FriendMakeTeam']
    # 输出目录
    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    print(f"Loading d20 from {d20_path} ...")
    d20 = pd.read_csv(d20_path)
    print(f"d20 shape: {d20.shape}")

    if os.path.exists(out_path):
        # use existing data
        merged = pd.read_csv(out_path)
        merged = d20.merge(merged, how='left', on=[CID, 'date'])

        excludes = set(merged.keys()).intersection(EXCLUDES)
        merged.drop(excludes, 1, inplace=True)

        merged.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"Saved merged data with level to {out_path}")
        return merged

    # fetch data from sql
    print("Fetching daily_level from SQL Server ...")
    level_df = fetch_daily_level_from_db()
    # level_df['date'] = level_df['dayiddate']
    # level_df.pop('dayiddate')
    d20[CID]  = d20[CID].astype(np.str)
    print(f"daily_level shape: {level_df.shape}")

    # merge
    print("Merging on ['characterid', 'date'] ...")
    merged = d20.merge(
        level_df,
        on=["characterid", "date"],
        how="left",
        validate="1:1",  # 每条 d20 记录对应 0 或 1 条等级数据
    )
    print(f"Merged shape: {merged.shape}")


    merged.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved merged data with level to {out_path}")
    return merged

def summarize_tns_rules_for_main_actions(
    rules_path: str = "process/2025/rules.xlsx",
    seq_path: str = "process/2025/seq_encode.csv",   # build_spmf_sequences 的输出
    out_csv: str = "output/2025/rules_summary.csv",
    main_actions = ("PVE", "FriendMake", "GuildJoin", "Levelup", "AchievementMake"),
    login_token: str = "Login",
    n_rules = 10,  # 每个 Main Action 最多保留 n_rules 条（含第1条自反替代表）；None=不限
) -> pd.DataFrame:
    """
    输出列: Main Action, No., Antecedent, Consequent, Supp., Conf.

    自反规则（A->A）处理：
      - Supp. = 出现过 A 的会话数（每个会话多次出现只记 1）
      - Conf. = Supp. / 会话总数 （≈ P(A|Login)）
      - 以“Login -> A”的形式放在每组第 1 行
      - 剔除原始的 A->A 与 Login->A 规则，避免重复

    其余规则：
      - 仅保留 consequent ∈ main_actions
      - 按 Conf. 降序排列
      - 若 n_rules 指定，则除自反行外保留前 n_rules-1 条
    """
    # ---------- 读取 rules ----------
    rules_p = Path(rules_path)
    if rules_p.suffix.lower() == ".csv":
        rules = pd.read_csv(rules_p)
    else:
        rules = pd.read_excel(rules_p)

    # 统一列名
    colmap = {c.lower(): c for c in rules.columns}
    need = {"antecedent", "consequent", "sup", "conf"}
    if not need.issubset(colmap):
        raise ValueError(f"缺少必要列: {list(need - set(colmap))}")
    rules = rules.rename(columns={
        colmap["antecedent"]: "antecedent",
        colmap["consequent"]: "consequent",
        colmap["sup"]: "sup",
        colmap["conf"]: "conf"
    })
    rules["sup"]  = pd.to_numeric(rules["sup"], errors="coerce")
    rules["conf"] = pd.to_numeric(rules["conf"], errors="coerce")

    # 仅保留主要行为为 consequent
    rules = rules[rules["consequent"].astype(str).isin(main_actions)].copy()

    # ---------- 读取会话序列，计算自反 Supp./Conf. ----------
    seq_p = Path(seq_path)
    seq = pd.read_csv(seq_p)
    if "actions_str" not in seq.columns:
        raise ValueError("seq_encode.csv 缺少列 'actions_str'")

    # 建立会话ID（优先使用 characterid, day, session_id；否则用行号）
    sess_cols = [c for c in ("characterid", "day", "session_id") if c in seq.columns]
    if sess_cols:
        sid = seq[sess_cols].astype(str).agg("|".join, axis=1)
    else:
        sid = seq.reset_index().rename(columns={"index": "_row"}).astype(str)["_row"]

    s = pd.DataFrame({"sid": sid, "actions_str": seq["actions_str"].fillna("").astype(str)})
    s["acts"] = s["actions_str"].str.split()

    # 展开后按 (sid, act) 去重，得到“会话是否出现该动作”
    long = s[["sid", "acts"]].explode("acts").dropna()
    long = long.drop_duplicates(subset=["sid", "acts"])
    # 每个动作的“出现过的会话数”
    pres_counts = long.groupby("acts")["sid"].nunique()
    # 会话总数
    n_sessions = int(s["sid"].nunique())

    def _self_supp(action: str) -> float:
        return float(pres_counts.get(action, 0))

    def _self_conf(action: str) -> float:
        return (pres_counts.get(action, 0) / n_sessions) if n_sessions > 0 else np.nan

    # ---------- 分组生成输出 ----------
    out_blocks = []
    for main_act in main_actions:
        grp = rules[rules["consequent"].astype(str) == main_act].copy()

        # 自反替代表：显示为 Login -> main_act（No.=1）
        supp_self = _self_supp(main_act)
        conf_self = _self_conf(main_act)
        self_row = pd.DataFrame([{
            "Main Action": main_act,
            "No.": 1,
            "Antecedent": login_token,
            "Consequent": main_act,
            "Supp.": supp_self,
            "Conf.": conf_self
        }])

        # 其他规则：剔除真正 A->A 与 Login->A，按 conf 降序
        others = grp[
            (grp["antecedent"].astype(str) != main_act) &
            (grp["antecedent"].astype(str) != login_token)
        ].copy().sort_values("sup", ascending=False, kind="mergesort")

        # 截断：包含自反行总数不超过 n_rules
        if n_rules is not None and n_rules >= 1:
            keep_k = max(n_rules - 1, 0)
            others = others.head(keep_k)

        if not others.empty:
            others_df = pd.DataFrame({
                "Main Action": main_act,
                "No.": range(2, 2 + len(others)),
                "Antecedent": others["antecedent"].astype(str).values,
                "Consequent": others["consequent"].astype(str).values,
                "Supp.": others["sup"].values,
                "Conf.": others["conf"].values
            })
            block = pd.concat([self_row, others_df], ignore_index=True)
        else:
            block = self_row

        out_blocks.append(block)

    result = pd.concat(out_blocks, ignore_index=True)

    # 保存
    out_p = Path(out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_p, index=False)
    return result


if __name__ == '__main__':
    # seq, selected_id = sample_and_fetch_sequences()
    # partySize = fetch_party_size_from_ids()
    # d_partysize = merge_sequence_with_partysize()
    spmf_seq = build_spmf_sequences()
    # spmf_seq = build_spmf_sequences_daylevel()
    java_results = run_spmf(params={"TNS": "2000 0.001 3 3 1"})
    # java_results = run_spmf(params={"TNS": "100 0.1 2 2 1"})
    rules = parse_spmf_rules_to_df()
    summarize_tns_rules_for_main_actions()
    df_cnt = build_session_rule_count()
    df_user_day = aggregate_rule_counts_by_consequent()
    method = ['pca', 'pca_varimax', 'pca_quartimax', 'fa', 'fa_varimax', 'fa_quartimax'][0]
    df_pca, loadings, er = run_pca_on_user_day_counts(method=method, cons_exclude=['Login',  'QuestComplete', 'SkillChange','Logout', 'Trade', 'PVP'],)
    # Downstream scoring requires the sampled panel keys and its own reference period.
    # calendar_scores.py projects zero counts on missing days and uses means over t-7:t-1.
    print("Rule mining complete. Run calendar_scores.py with the sampled panel and user_day_rule_counts.csv.")
