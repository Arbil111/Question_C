"""C 题问题四-问题二：逐日逐时电价下的 7 日滚动时域计划 + 实际执行模型。

为什么不用“全年实际数据 LP”
--------------------------
若在 2025-01-01 就把全年实际负荷、实际光伏全部代入一个 LP，等价于假设每天
0:00 都能预知未来，紧急购电 Q 必然为 0，不符合“制定计划时不知道实际值”的
现实逻辑。因此本文件采用滚动时域：

    阶段 1（计划）：每天 0:00，只用此前历史数据预测未来 H=7 天的负荷、光伏，
                     并把附件4的逐日逐时电价视为给定的价格曲线，解一个 H 天
                     联合 LP，得到窗口内每天的计划购电量 E、充电功率 G、放电
                     功率 P、计划储电量 S。
    阶段 2（执行）：只执行窗口第一天的 E、G、P，代入当天实际负荷、实际光伏；
                     实际供电不足的部分用紧急购电 Q 补齐，Q 的价格为同时刻
                     电价的 5 倍。第二天 0:00 用新数据重新滚动。

预测方法
--------
负荷每天在以下四种方法中，按“过去 14 天滚动 MAE”自动选择：
    persistence  前一日实际曲线
    ma3          过去 3 天同一时刻均值
    ma7          过去 7 天同一时刻均值
    weekday      过去 4 个相同星期几的同一时刻均值
光伏固定取 ma3 与 ma7 的逐时段平均，即 (ma3 + ma7) / 2。

2025-01-01 没有历史数据，负荷、光伏均使用附件1给出的典型日曲线作为先验预测。
对窗口内第 h>0 天，负荷按选定方法使用窗口起点之前的数据；光伏固定用窗口
起点前最近 3 天和 7 天同一时刻均值的平均。所有预测只使用当天 0:00 之前的
数据，不读取未来实际值。

模型口径
--------
* 时间粒度 10 分钟，每天 144 个时段；结果输出 2025-02-01 至 2025-12-31。
* 电价使用附件4的 `price[d, i]`（365×144，2025-01-01 至 2025-12-31），
  不再使用附件1的固定 144 点电价；附件1只保留典型负荷、典型光伏作为首日先验。
* 计划 LP 的目标是计划购电费用 `sum(k_{d,i} E_{d,i})`。
* 负荷平衡（计划阶段）：
      E_i / DT + PV_forecast_i + ETA * P_i >= L_forecast_i + G_i
* 储能递推：
      S_i = S_{i-1} + ETA * G_i * DT - P_i * DT
* 约束：
      0 <= E_i
      0 <= G_i, P_i <= 5000
      1200 <= S_i <= 10800
      S_{-1} = 当日 0:00 实际储电量
      每个 7 日窗口最后一天 S_{143} >= 6000（窗口末端运行备用下限）
      窗口内其他日末允许低于 6000，以保留跨日调度空间
* 预测误差备用裕度：
      用过去 14 天“实际净负荷 - 预测净负荷”的正误差的 80% 分位数，作为
      逐时段备用裕度加在计划负荷上；它来自历史数据，不读取未来。
* 实际执行：
      Q_i = max(0, (L_actual_i + G_i - PV_actual_i - ETA * P_i) * DT - E_i)
* 实际费用：
      sum(k_{d,i} E_{d,i}) + 5 * sum(k_{d,i} Q_{d,i})

运行
----
    python C4_Q2.py                 # 滚动求解并写 result4-2.xlsx
    python C4_Q2.py --no-export     # 只求解、打印
    python C4_Q2.py --days 40       # 只跑前 40 天，用于调试
"""

from __future__ import annotations

import argparse
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
from openpyxl import Workbook, load_workbook
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

# ---------------------------------------------------------------------------
# 路径与参数
# ---------------------------------------------------------------------------
ATTACHMENT_DIR = Path(
    r"D:\WPS文件存放\竞赛科研相关\比赛文件\数模竞赛\C题\C题\附件"
)
RESULT_PATH = Path(__file__).with_name("result4-2.xlsx")

N = 144                    # 每天 144 个 10 分钟时段
DT = 1.0 / 6.0             # 每个时段 1/6 h
DAYS = 365                 # 2025 年全年
ETA = 0.9                  # 充放电效率
SOC_INIT = 6000.0          # 2025-01-01 00:00 储电量，kWh
SOC_MIN = 1200.0           # 储电量下限，kWh
SOC_MAX = 10800.0          # 储电量上限，kWh
G_MAX = 5000.0             # 最大充电功率，kW（交流侧）
P_MAX = 5000.0             # 最大放电功率，kW（电池侧）
HORIZON = 7                # 滚动时域天数
WINDOW_TERMINAL_SOC = 6000.0  # 滚动窗口末端的运行备用下限，kWh
EMERGENCY_MULTIPLIER = 5.0   # 紧急购电电价倍率

OUTPUT_FIRST_DAY = 31      # 0-based，2025-02-01
OUTPUT_LAST_DAY = 365      # 不含

FORECAST_METHODS = ("persistence", "ma3", "ma7", "weekday")
PV_METHOD = "ma3+ma7"      # 光伏固定为 ma3 与 ma7 的逐时段平均
VALIDATION_DAYS = 14       # 用过去 14 天做滚动 MAE 选择
RESERVE_QUANTILE = 0.8     # 历史净负荷预测误差的分位数，作为计划备用裕度
TOL = 1e-6


# ---------------------------------------------------------------------------
# 数据读取
# ---------------------------------------------------------------------------
def _read_attachment1() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取附件1：电价、典型日负荷、典型日光伏（各 144 点）。"""
    path = ATTACHMENT_DIR / "附件1.xlsx"
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb["Sheet1"]
        prices, loads, pvs = [], [], []
        for row in ws.iter_rows(min_row=2, max_col=4, values_only=True):
            if row[1] is None:
                continue
            prices.append(float(row[1]))
            loads.append(float(row[2]))
            pvs.append(float(row[3]))
    finally:
        wb.close()

    price = np.asarray(prices, dtype=float)
    load = np.asarray(loads, dtype=float)
    pv = np.asarray(pvs, dtype=float)
    for name, arr in (("电价", price), ("典型负荷", load), ("典型光伏", pv)):
        if arr.size != N:
            raise ValueError(f"附件1的{name}应有 {N} 个点，实际 {arr.size} 个")
    return price, load, pv


def _read_actual_series() -> tuple[np.ndarray, np.ndarray]:
    """读取附件2：实际负荷、实际光伏，形状 (365, 144)，单位 kW。"""
    path = ATTACHMENT_DIR / "附件2.xlsx"
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        series = []
        for sheet_name in ("小区负载", "光伏发电实际功率"):
            ws = wb[sheet_name]
            rows = []
            for row in ws.iter_rows(min_row=2, max_col=145, values_only=True):
                if row[0] is None:
                    continue
                values = row[1:145]
                if len(values) != N:
                    raise ValueError(f"{sheet_name} 列数不是 {N + 1}")
                rows.append([float(v) for v in values])
            arr = np.asarray(rows, dtype=float)
            if arr.shape != (DAYS, N):
                raise ValueError(
                    f"{sheet_name} 形状应为 {(DAYS, N)}，实际 {arr.shape}"
                )
            series.append(arr)
    finally:
        wb.close()
    return series[0], series[1]


def _read_attachment4_prices() -> np.ndarray:
    """读取附件4：逐日逐时电价，形状 (365, 144)，单位 元/kWh。

    附件4第一行为日期和 144 个时点（0:10 至次日 0:00），时间列顺序与
    附件2相同。题目明确要求把附件4的价格视为给定价格曲线，因此这里只做
    形状、日期、有限性和非负性检查，不对价格做预测或平滑。
    """
    path = ATTACHMENT_DIR / "附件4.xlsx"
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb.active
        rows = ws.iter_rows(values_only=True)
        header = next(rows)
        if header is None or len(header) != N + 1:
            raise ValueError(f"附件4表头应有 {N + 1} 列，实际 {len(header or ())} 列")

        dates: list[object] = []
        prices: list[list[float]] = []
        for row in rows:
            if row is None or row[0] is None:
                continue
            values = row[1:N + 1]
            if len(values) != N or any(v is None for v in values):
                raise ValueError("附件4的日期行存在缺失价格")
            dates.append(row[0])
            prices.append([float(v) for v in values])
    finally:
        wb.close()

    arr = np.asarray(prices, dtype=float)
    if arr.shape != (DAYS, N):
        raise ValueError(f"附件4价格形状应为 {(DAYS, N)}，实际 {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("附件4存在非有限价格")
    if (arr < 0).any():
        raise ValueError("附件4出现负电价")

    first = dates[0]
    last = dates[-1]
    if isinstance(first, datetime):
        first = first.date()
    if isinstance(last, datetime):
        last = last.date()
    if first != date(2025, 1, 1) or last != date(2025, 12, 31):
        raise ValueError(f"附件4日期范围异常: {first} ~ {last}")
    if len(dates) != DAYS:
        raise ValueError(f"附件4应有 {DAYS} 天，实际 {len(dates)} 天")
    actual_dates = [
        row.date() if isinstance(row, datetime) else row
        for row in dates
    ]
    expected_dates = [first + timedelta(days=k) for k in range(DAYS)]
    if actual_dates != expected_dates:
        raise ValueError("附件4日期不是连续的 2025 年日期")
    return arr


# ---------------------------------------------------------------------------
# 历史预测
# ---------------------------------------------------------------------------
def _average_ma3_ma7(history: np.ndarray, end: int) -> np.ndarray:
    """返回 end 之前最近 3 天与最近 7 天同一时刻均值的平均。"""
    lo3 = max(0, end - 3)
    lo7 = max(0, end - 7)
    return 0.5 * (
        history[lo3:end].mean(axis=0) + history[lo7:end].mean(axis=0)
    )


def _forecast(
    history: np.ndarray,
    day: int,
    method: str,
    fallback: np.ndarray,
) -> np.ndarray:
    """用 day 之前的历史 forecast day 当天曲线。

    history 的形状是 (day, 144)，只包含 day 之前的数据；不会读取未来。
    """
    if day <= 0:
        return np.asarray(fallback, dtype=float).copy()

    if method == "persistence":
        return history[day - 1].copy()

    if method == "ma3":
        lo = max(0, day - 3)
        return history[lo:day].mean(axis=0)

    if method == "ma7":
        lo = max(0, day - 7)
        return history[lo:day].mean(axis=0)

    if method == PV_METHOD:
        return _average_ma3_ma7(history, day)

    if method == "weekday":
        idx = [day - 7 * k for k in range(1, 5) if day - 7 * k >= 0]
        if idx:
            return history[idx].mean(axis=0)
        return _forecast(history, day, "ma7", fallback)

    raise ValueError(f"未知预测方法: {method}")


def _method_mae(
    actual: np.ndarray,
    day: int,
    method: str,
    fallback: np.ndarray,
) -> float:
    """计算 method 在 day 之前最近 VALIDATION_DAYS 天的滚动 MAE。"""
    targets = range(max(1, day - VALIDATION_DAYS), day)
    errors = []
    for t in targets:
        # 对历史目标日 t，只使用 t 之前的数据，避免未来信息。
        fc = _forecast(actual[:t], t, method, fallback)
        errors.append(float(np.mean(np.abs(fc - actual[t]))))
    if not errors:
        return float("inf")
    return float(np.mean(errors))


def _choose_method(
    actual: np.ndarray,
    day: int,
    fallback: np.ndarray,
) -> str:
    """按过去 VALIDATION_DAYS 天 MAE 选择预测方法。"""
    if day <= 0:
        return "typical"
    scores = {
        method: _method_mae(actual, day, method, fallback)
        for method in FORECAST_METHODS
    }
    # 分数相同时按 FORECAST_METHODS 的顺序，优先 persistence。
    return min(
        FORECAST_METHODS,
        key=lambda m: (scores[m], FORECAST_METHODS.index(m)),
    )


def _forecast_reserve(
    load_actual: np.ndarray,
    pv_actual: np.ndarray,
    day: int,
    method_load: str,
    method_pv: str,
    fallback_load: np.ndarray,
    fallback_pv: np.ndarray,
    quantile: float,
) -> np.ndarray:
    """用历史净负荷预测误差的分位数生成逐时段备用裕度。

    对 day 之前最近 VALIDATION_DAYS 天，重新计算“如果当时用同一预测方法，
    实际净负荷会比预测净负荷高多少”，只保留正误差（低估负荷的部分），
    再取每个时段的 quantile 分位数。该向量只在计划阶段加到预测负荷上。
    """
    if day <= 1 or quantile <= 0:
        return np.zeros(N)

    errors = []
    for t in range(max(1, day - VALIDATION_DAYS), day):
        fc_load = _forecast(load_actual[:t], t, method_load, fallback_load)
        fc_pv = _forecast(pv_actual[:t], t, method_pv, fallback_pv)
        actual_net = load_actual[t] - pv_actual[t]
        forecast_net = fc_load - fc_pv
        errors.append(actual_net - forecast_net)

    if not errors:
        return np.zeros(N)
    positive = np.maximum(0.0, np.asarray(errors))
    return np.quantile(positive, quantile, axis=0)


# ---------------------------------------------------------------------------
# 滚动时域 LP
# ---------------------------------------------------------------------------
def _forecast_multi(
    history: np.ndarray,
    origin: int,
    target: int,
    method: str,
    fallback: np.ndarray,
) -> np.ndarray:
    """用 origin 之前的历史预测 target 日曲线（target >= origin）。

    对窗口内未来日，绝不能调用 `actual[:target]` 后再取 target 当天实际值；
    这里只使用 `history[:origin]`，避免未来信息泄漏。
    """
    if origin <= 0:
        return np.asarray(fallback, dtype=float).copy()

    if method == "persistence":
        return history[origin - 1].copy()

    if method == "ma3":
        lo = max(0, origin - 3)
        return history[lo:origin].mean(axis=0)

    if method == "ma7":
        lo = max(0, origin - 7)
        return history[lo:origin].mean(axis=0)

    if method == PV_METHOD:
        return _average_ma3_ma7(history, origin)

    if method == "weekday":
        # target 之前的同星期几，必须早于 origin；窗口内 h<=6 时均满足。
        idx = [
            target - 7 * k
            for k in range(1, 5)
            if target - 7 * k >= 0 and target - 7 * k < origin
        ]
        if idx:
            return history[idx].mean(axis=0)
        lo = max(0, origin - 7)
        return history[lo:origin].mean(axis=0)

    raise ValueError(f"未知预测方法: {method}")


def _solve_horizon_lp(
    load_forecast: np.ndarray,
    pv_forecast: np.ndarray,
    price: np.ndarray,
    soc_start: float,
    terminal_low: float,
):
    """解 H 天滚动时域 LP。

    变量按天排列：x[h] = [E(144), G(144), P(144), S(144)]。
    只有窗口最后一天 24:00 施加 S>=terminal_low，窗口内日末不强制 6000。
    """
    horizon = len(load_forecast)
    n = N
    width = 4 * n
    total = width * horizon
    if price.shape != (horizon, n):
        raise ValueError(
            f"price 形状应为 {(horizon, n)}，实际 {price.shape}"
        )

    c = np.zeros(total)
    for h in range(horizon):
        c[h * width:h * width + n] = price[h]

    # 负荷平衡：-(E)/DT - ETA*P + G <= PV - L
    rows, cols, vals, b_ub = [], [], [], []
    row = 0
    for h in range(horizon):
        base = h * width
        for i in range(n):
            rows.extend([row, row, row])
            cols.extend([base + i, base + n + i, base + 2 * n + i])
            vals.extend([-1.0 / DT, 1.0, -ETA])
            b_ub.append(pv_forecast[h, i] - load_forecast[h, i])
            row += 1
    a_ub = coo_matrix((vals, (rows, cols)), shape=(row, total)).tocsr()

    # 储能递推：S_i - S_{i-1} - ETA*DT*G_i + DT*P_i = 0
    rows, cols, vals, b_eq = [], [], [], []
    row = 0
    for h in range(horizon):
        base = h * width
        for i in range(n):
            rows.append(row)
            cols.append(base + 3 * n + i)
            vals.append(1.0)
            if i > 0:
                rows.append(row)
                cols.append(base + 3 * n + i - 1)
                vals.append(-1.0)
                b_eq.append(0.0)
            elif h > 0:
                rows.append(row)
                cols.append((h - 1) * width + 3 * n + n - 1)
                vals.append(-1.0)
                b_eq.append(0.0)
            else:
                b_eq.append(soc_start)
            rows.extend([row, row])
            cols.extend([base + n + i, base + 2 * n + i])
            vals.extend([-ETA * DT, DT])
            row += 1
    a_eq = coo_matrix((vals, (rows, cols)), shape=(row, total)).tocsr()

    lb = np.zeros(total)
    ub = np.full(total, np.inf)
    for h in range(horizon):
        base = h * width
        ub[base + n:base + 3 * n] = min(G_MAX, P_MAX)
        lb[base + 3 * n:base + 4 * n] = SOC_MIN
        ub[base + 3 * n:base + 4 * n] = SOC_MAX

    last = (horizon - 1) * width + 3 * n + n - 1
    lb[last] = terminal_low
    ub[last] = SOC_MAX

    return linprog(
        c=c,
        A_ub=a_ub,
        b_ub=np.asarray(b_ub),
        A_eq=a_eq,
        b_eq=np.asarray(b_eq),
        bounds=list(zip(lb, ub)),
        method="highs",
        options={"disp": False},
    )


def _solve_horizon(
    load_forecast: np.ndarray,
    pv_forecast: np.ndarray,
    price: np.ndarray,
    soc_start: float,
    terminal_low: float,
):
    """解 H 天窗口；末端目标不可行时，退回仅保 SOC 上下界。"""
    res = _solve_horizon_lp(
        load_forecast, pv_forecast, price, soc_start, terminal_low
    )
    if res.success:
        x = res.x.reshape(len(load_forecast), 4, N)
        return x, True

    res = _solve_horizon_lp(
        load_forecast, pv_forecast, price, soc_start, SOC_MIN
    )
    if not res.success:
        return None, False
    x = res.x.reshape(len(load_forecast), 4, N)
    return x, False


# ---------------------------------------------------------------------------
# 滚动求解
# ---------------------------------------------------------------------------
def run_rolling(
    load_actual: np.ndarray,
    pv_actual: np.ndarray,
    price: np.ndarray,
    typical_load: np.ndarray,
    typical_pv: np.ndarray,
    reserve_quantile: float = RESERVE_QUANTILE,
):
    """每天滚动求解 H=7 天窗口，只执行窗口第一天。"""
    days = load_actual.shape[0]
    if price.shape != (days, N):
        raise ValueError(
            f"price 形状应为 {(days, N)}，实际 {price.shape}"
        )
    e_plan = np.zeros((days, N))
    q_actual = np.zeros((days, N))
    g_plan = np.zeros((days, N))
    p_plan = np.zeros((days, N))
    s_plan = np.zeros((days, N))

    load_forecast = np.zeros((days, N))
    pv_forecast = np.zeros((days, N))
    reserve_plan = np.zeros((days, N))
    method_load = []
    method_pv = []

    soc = SOC_INIT
    t0 = time.perf_counter()
    relaxed_days = []

    for d in range(days):
        h_eff = min(HORIZON, days - d)
        if d == 0:
            m_load = "typical"
            m_pv = "typical"
        else:
            m_load = _choose_method(load_actual, d, typical_load)
            m_pv = PV_METHOD

        method_load.append(m_load)
        method_pv.append(m_pv)

        # 生成窗口内 h_eff 天的预测；只使用 actual[:d]。
        load_fc = np.empty((h_eff, N))
        pv_fc = np.empty((h_eff, N))
        for h in range(h_eff):
            target = d + h
            if d == 0:
                load_fc[h] = typical_load
                pv_fc[h] = typical_pv
            else:
                load_fc[h] = _forecast_multi(
                    load_actual[:d], d, target, m_load, typical_load
                )
                pv_fc[h] = _forecast_multi(
                    pv_actual[:d], d, target, m_pv, typical_pv
                )

        reserve = _forecast_reserve(
            load_actual,
            pv_actual,
            d,
            m_load,
            m_pv,
            typical_load,
            typical_pv,
            reserve_quantile,
        )
        reserve_plan[d] = reserve
        load_forecast[d] = load_fc[0]
        pv_forecast[d] = pv_fc[0]

        x, strict = _solve_horizon(
            load_fc + reserve[None, :],
            pv_fc,
            price[d:d + h_eff],
            soc,
            WINDOW_TERMINAL_SOC,
        )
        if x is None:
            raise RuntimeError(f"第 {d + 1} 天滚动窗口 LP 无可行解")
        if not strict:
            relaxed_days.append(d)

        # 只执行窗口第一天。
        e = np.where(np.abs(x[0, 0]) < 1e-9, 0.0, x[0, 0])
        g = np.where(np.abs(x[0, 1]) < 1e-9, 0.0, x[0, 1])
        p = np.where(np.abs(x[0, 2]) < 1e-9, 0.0, x[0, 2])
        s = x[0, 3]

        e_plan[d] = e
        g_plan[d] = g
        p_plan[d] = p
        s_plan[d] = s

        # 实际执行：计划 E/G/P 固定，实际负荷、光伏偏差由 Q 补足。
        q = np.maximum(
            0.0,
            (load_actual[d] + g - pv_actual[d] - ETA * p) * DT - e,
        )
        q = np.where(q < 1e-9, 0.0, q)
        q_actual[d] = q

        soc = float(s[-1])

    elapsed = time.perf_counter() - t0

    plan_cost_daily = (price * e_plan).sum(axis=1)
    emergency_cost_daily = (
        EMERGENCY_MULTIPLIER * (price * q_actual).sum(axis=1)
    )

    return {
        "days": days,
        "horizon": HORIZON,
        "E": e_plan,
        "Q": q_actual,
        "G": g_plan,
        "P": p_plan,
        "S": s_plan,
        "price": price,
        "load_actual": load_actual[:days],
        "pv_actual": pv_actual[:days],
        "load_forecast": load_forecast,
        "pv_forecast": pv_forecast,
        "reserve": reserve_plan,
        "reserve_quantile": reserve_quantile,
        "method_load": method_load,
        "method_pv": method_pv,
        "plan_cost_daily": plan_cost_daily,
        "emergency_cost_daily": emergency_cost_daily,
        "elapsed": elapsed,
        "relaxed_days": relaxed_days,
    }


# ---------------------------------------------------------------------------
# 结果展示
# ---------------------------------------------------------------------------
def interval_label(i: int) -> str:
    def hhmm(minutes: int) -> str:
        if minutes == 24 * 60:
            return "24:00"
        return f"{minutes // 60:02d}:{minutes % 60:02d}"

    return f"{hhmm(i * 10)}-{hhmm((i + 1) * 10)}"


def date_label(day_index: int) -> str:
    return (date(2025, 1, 1) + timedelta(days=day_index)).isoformat()


def report(model: dict) -> None:
    days = model["days"]
    e = model["E"]
    q = model["Q"]
    g = model["G"]
    p = model["P"]
    s = model["S"]
    price = model["price"]

    total_plan_energy = float(e.sum())
    total_plan_cost = float(model["plan_cost_daily"].sum())
    total_emergency_energy = float(q.sum())
    total_emergency_cost = float(model["emergency_cost_daily"].sum())
    total_cost = total_plan_cost + total_emergency_cost

    emergency_mask = q > TOL
    emergency_intervals = int(emergency_mask.sum())
    emergency_days = int(np.any(emergency_mask, axis=1).sum())
    simultaneous = int(np.sum((g > TOL) & (p > TOL)))

    print("=" * 72)
    print(
        f"问题四-问题二：逐日逐时电价 + {model.get('horizon', HORIZON)}日滚动时域 + 实际执行"
    )
    print("=" * 72)
    print(f"计划天数: {days}（结果输出 2025-02-01 起）")
    print(f"滚动窗口: {model.get('horizon', HORIZON)} 天；仅窗口末端要求 24:00 >= 6000 kWh")
    print(f"滚动求解耗时: {model['elapsed']:.2f} s")
    if model["relaxed_days"]:
        print(f"窗口末端目标放宽的天数: {len(model['relaxed_days'])}")
    print("-" * 72)
    print(f"费用与电量（全年 {days} 天，含 1 月预热）")
    print(f"计划购电量:       {total_plan_energy:,.4f} kWh")
    print(f"计划购电费:       {total_plan_cost:,.4f} 元")
    print(f"紧急购电量:       {total_emergency_energy:,.4f} kWh")
    print(f"紧急购电费:       {total_emergency_cost:,.4f} 元")
    print(f"总费用:           {total_cost:,.4f} 元")
    print(f"紧急购电时段数:   {emergency_intervals}")
    print(f"发生紧急购电天数: {emergency_days}")
    print(f"单时段最大紧急量: {float(q.max()):,.4f} kWh")
    print(f"储电量范围:       {float(s.min()):,.4f} ~ {float(s.max()):,.4f} kWh")
    print(f"期末储电量:       {float(s[-1, -1]):,.4f} kWh")
    print(f"同时充放电时段数: {simultaneous}")
    reserve = model["reserve"]
    print(
        f"计划备用裕度:     均值 {float(reserve.mean()):,.4f} kW，"
        f"最大 {float(reserve.max()):,.4f} kW"
        f"（历史正误差 {model['reserve_quantile']:.0%} 分位）"
    )

    first = min(OUTPUT_FIRST_DAY, days)
    last = min(OUTPUT_LAST_DAY, days)
    if last > first:
        out = slice(first, last)
        out_plan_energy = float(e[out].sum())
        out_plan_cost = float(model["plan_cost_daily"][out].sum())
        out_q_energy = float(q[out].sum())
        out_q_cost = float(model["emergency_cost_daily"][out].sum())
        out_q_intervals = int((q[out] > TOL).sum())
        out_q_days = int(np.any(q[out] > TOL, axis=1).sum())
        print("-" * 72)
        print("输出区间 2025-02-01 至 2025-12-31（与 result4-2.xlsx 对应）")
        print(f"计划购电量:       {out_plan_energy:,.4f} kWh")
        print(f"计划购电费:       {out_plan_cost:,.4f} 元")
        print(f"紧急购电量:       {out_q_energy:,.4f} kWh")
        print(f"紧急购电费:       {out_q_cost:,.4f} 元")
        print(f"总费用:           {out_plan_cost + out_q_cost:,.4f} 元")
        print(f"紧急购电时段数:   {out_q_intervals}")
        print(f"发生紧急购电天数: {out_q_days}")

    print("-" * 72)
    print("预测误差（仅统计输出区间 2025-02-01 至 2025-12-31）")
    if last > first:
        load_err = model["load_forecast"][first:last] - model["load_actual"][first:last]
        pv_err = model["pv_forecast"][first:last] - model["pv_actual"][first:last]
        print(
            f"负荷 MAE: {np.mean(np.abs(load_err)):.4f} kW，"
            f"RMSE: {np.sqrt(np.mean(load_err ** 2)):.4f} kW"
        )
        print(
            f"光伏 MAE: {np.mean(np.abs(pv_err)):.4f} kW，"
            f"RMSE: {np.sqrt(np.mean(pv_err ** 2)):.4f} kW"
        )
    print("负荷预测方法使用次数:")
    for m in FORECAST_METHODS + ("typical",):
        c = model["method_load"].count(m)
        if c:
            print(f"  {m:<12} {c:>4} 天")
    print("光伏预测方法使用次数:")
    for m in (PV_METHOD, "typical"):
        c = model["method_pv"].count(m)
        if c:
            print(f"  {m:<12} {c:>4} 天")

    print("\n" + "=" * 72)
    print("题目指定日期的结果")
    print("=" * 72)
    selected = (
        (78, "2025-03-20"),
        (171, "2025-06-21"),
        (265, "2025-09-23"),
        (354, "2025-12-21"),
    )
    for day_index, day_str in selected:
        if day_index >= days:
            continue
        print(f"\n[{day_str}]")
        print("表 1：计划购电量")
        print(f"{'时间段':<14}{'购电量/kWh':>14}{'电价/(元/kWh)':>16}")
        for hour in range(10, 23, 2):
            i = hour * 6
            print(
                f"{interval_label(i):<14}"
                f"{e[day_index, i]:>14.4f}{price[day_index, i]:>16.4f}"
            )

        print("表 2：储能充放电量（按 4 小时汇总）")
        print(
            f"{'时间段':<14}{'充电量/kWh':>14}"
            f"{'放电量(到微网)/kWh':>22}{'期末储电量/kWh':>18}"
        )
        for k in range(6):
            sl = slice(k * 24, (k + 1) * 24)
            charge = float(g[day_index, sl].sum() * DT)
            discharge = float(ETA * p[day_index, sl].sum() * DT)
            soc_end = float(s[day_index, (k + 1) * 24 - 1])
            print(
                f"{k * 4:02d}:00-{(k + 1) * 4:02d}:00"
                f"{charge:>14.4f}{discharge:>22.4f}{soc_end:>18.4f}"
            )

        print("表 3：紧急购电量")
        idx = np.where(q[day_index] > TOL)[0]
        if idx.size == 0:
            print("无紧急购电")
        else:
            print(f"{'时间段':<14}{'紧急购电量/kWh':>18}")
            for i in idx:
                print(f"{interval_label(int(i)):<14}{q[day_index, i]:>18.4f}")
        print(
            f"日计划购电量: {e[day_index].sum():,.4f} kWh；"
            f"日计划购电费: {(price[day_index] * e[day_index]).sum():,.4f} 元；"
            f"日紧急购电量: {q[day_index].sum():,.4f} kWh；"
            f"日总费用: {model['plan_cost_daily'][day_index] + model['emergency_cost_daily'][day_index]:,.4f} 元"
        )


# ---------------------------------------------------------------------------
# Excel 输出
# ---------------------------------------------------------------------------
def export_result(path: Path, model: dict) -> None:
    wb = Workbook(write_only=True)

    ws1 = wb.create_sheet("计划购电量")
    ws1.append(["日期", "时段", "购电量/kWh", "电价/(元/kWh)", "购电费/元"])

    header2 = ["日期", "0:00储电量/kWh"]
    for k in range(6):
        header2 += [
            f"{k * 4:02d}:00-{(k + 1) * 4:02d}:00充电量/kWh",
            f"{k * 4:02d}:00-{(k + 1) * 4:02d}:00放电量/kWh",
        ]
    header2.append("24:00储电量/kWh")
    ws2 = wb.create_sheet("充放电量")
    ws2.append(header2)

    ws3 = wb.create_sheet("紧急购电量")
    ws3.append(["日期", "紧急购电时间段", "紧急购电量/kWh"])

    ws4 = wb.create_sheet("日汇总")
    ws4.append(
        [
            "日期",
            "计划购电量/kWh",
            "计划购电费/元",
            "紧急购电量/kWh",
            "紧急购电费/元",
            "总费用/元",
            "24:00储电量/kWh",
        ]
    )

    ws5 = wb.create_sheet("预测误差")
    ws5.append(["日期", "负荷MAE/kW", "光伏MAE/kW"])

    e = model["E"]
    q = model["Q"]
    g = model["G"]
    p = model["P"]
    s = model["S"]
    price = model["price"]
    load_fc = model["load_forecast"]
    pv_fc = model["pv_forecast"]
    load_actual = model["load_actual"]
    pv_actual = model["pv_actual"]

    days = model["days"]
    last_day = min(OUTPUT_LAST_DAY, days)
    for d in range(OUTPUT_FIRST_DAY, last_day):
        dstr = date_label(d)
        base = d * N

        for i in range(N):
            ws1.append(
                [
                    dstr,
                    interval_label(i),
                    round(float(e[d, i]), 6),
                    round(float(price[d, i]), 6),
                    round(float(price[d, i] * e[d, i]), 6),
                ]
            )

        # 按 4 小时汇总充放电量；0:00 储电量为前一日 24:00 的值。
        soc_start = SOC_INIT if d == 0 else float(s[d - 1, -1])
        row2 = [dstr, round(soc_start, 6)]
        for k in range(6):
            sl = slice(k * 24, (k + 1) * 24)
            row2 += [
                round(float(g[d, sl].sum() * DT), 6),
                round(float(ETA * p[d, sl].sum() * DT), 6),
            ]
        row2.append(round(float(s[d, -1]), 6))
        ws2.append(row2)

        for i in range(N):
            if q[d, i] > TOL:
                ws3.append(
                    [
                        dstr,
                        interval_label(i),
                        round(float(q[d, i]), 6),
                    ]
                )

        ws4.append(
            [
                dstr,
                round(float(e[d].sum()), 6),
                round(float(model["plan_cost_daily"][d]), 6),
                round(float(q[d].sum()), 6),
                round(float(model["emergency_cost_daily"][d]), 6),
                round(
                    float(
                        model["plan_cost_daily"][d]
                        + model["emergency_cost_daily"][d]
                    ),
                    6,
                ),
                round(float(s[d, -1]), 6),
            ]
        )

        ws5.append(
            [
                dstr,
                round(float(np.mean(np.abs(load_fc[d] - load_actual[d]))), 6),
                round(float(np.mean(np.abs(pv_fc[d] - pv_actual[d]))), 6),
            ]
        )

    # 参数、方法、费用汇总
    ws6 = wb.create_sheet("模型说明")
    total_plan = float(e.sum())
    total_plan_cost = float(model["plan_cost_daily"].sum())
    total_q = float(q.sum())
    total_q_cost = float(model["emergency_cost_daily"].sum())
    first = min(OUTPUT_FIRST_DAY, days)
    last = min(OUTPUT_LAST_DAY, days)
    if last > first:
        out = slice(first, last)
        out_plan = float(e[out].sum())
        out_plan_cost = float(model["plan_cost_daily"][out].sum())
        out_q = float(q[out].sum())
        out_q_cost = float(model["emergency_cost_daily"][out].sum())
        load_mae = float(
            np.mean(
                np.abs(
                    load_fc[first:last] - load_actual[first:last]
                )
            )
        )
        pv_mae = float(
            np.mean(
                np.abs(
                    pv_fc[first:last] - pv_actual[first:last]
                )
            )
        )
    else:
        out_plan = out_plan_cost = out_q = out_q_cost = 0.0
        load_mae = pv_mae = float("nan")

    for row in (
        ["项目", "取值/说明"],
        ["模型", "问题四-问题二：逐日逐时电价 + 7日滚动时域 LP + 实际执行"],
        ["电价数据", "附件4逐日逐时价格（365×144），视为给定的价格曲线"],
        ["预测方法", "负荷按过去14天MAE在 persistence/ma3/ma7/weekday 中自动选择；光伏固定 (ma3+ma7)/2"],
        ["备用裕度", f"历史净负荷正误差的 {model['reserve_quantile']:.0%} 分位，逐时段"],
        ["初始储电量", "6000 kWh（2025-01-01 00:00）"],
        ["滚动窗口", "7 天；每天只执行窗口第一天，次日重新滚动"],
        ["窗口末端下限", "每个 7 日窗口最后一天 24:00 储电量不低于 6000 kWh；窗口内日末可低于 6000"],
        ["储能容量", "1200~10800 kWh"],
        ["最大充/放电功率", "5000 kW"],
        ["充放电效率", "0.9"],
        ["紧急购电倍率", "5.0"],
        ["统计区间", "2025-02-01 至 2025-12-31（1月仅作滚动预热）"],
        ["计划购电量（输出区间）", f"{out_plan:.4f} kWh"],
        ["计划购电费（输出区间）", f"{out_plan_cost:.4f} 元"],
        ["紧急购电量（输出区间）", f"{out_q:.4f} kWh"],
        ["紧急购电费（输出区间）", f"{out_q_cost:.4f} 元"],
        ["总费用（输出区间）", f"{out_plan_cost + out_q_cost:.4f} 元"],
        ["全年计划购电量（含1月预热）", f"{total_plan:.4f} kWh"],
        ["全年总费用（含1月预热）", f"{total_plan_cost + total_q_cost:.4f} 元"],
        ["输出区间负荷MAE", f"{load_mae:.4f} kW"],
        ["输出区间光伏MAE", f"{pv_mae:.4f} kW"],
        ["说明", "计划阶段只使用历史数据；实际执行时才代入实际负荷/光伏。"],
    ):
        ws6.append(row)

    wb.save(path)
    print(f"\n结果已写入: {path}")


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="问题四-问题二：逐日逐时电价 + 7日滚动时域")
    parser.add_argument(
        "--days",
        type=int,
        default=DAYS,
        help="只使用前 N 天（默认 365，仅用于调试）",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="不写 result4-2.xlsx",
    )
    parser.add_argument(
        "--reserve-quantile",
        type=float,
        default=RESERVE_QUANTILE,
        help="历史净负荷正误差的备用分位数，0~1；0 表示不加备用",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULT_PATH,
        help="结果文件路径",
    )
    args = parser.parse_args(argv)

    if not (1 <= args.days <= DAYS):
        parser.error(f"--days 必须在 1~{DAYS} 之间")
    if not (0.0 <= args.reserve_quantile <= 1.0):
        parser.error("--reserve-quantile 必须在 0~1 之间")

    _, typical_load, typical_pv = _read_attachment1()
    load_actual, pv_actual = _read_actual_series()
    price = _read_attachment4_prices()

    model = run_rolling(
        load_actual[:args.days],
        pv_actual[:args.days],
        price[:args.days],
        typical_load,
        typical_pv,
        reserve_quantile=args.reserve_quantile,
    )
    report(model)

    if not args.no_export:
        export_result(args.output, model)


if __name__ == "__main__":
    main()
