"""C 题问题四-问题三：逐日逐时电价下的 0/6/12/18 滚动修正与方式A结算。

模型口径
========
* 每天 0:00 用 0:00 的光伏整点预报制定原计划 E，并确定 0:00--6:00 的执行量。
* 6:00、12:00、18:00 分别用新的光伏整点预报，重新优化当天剩余时段；
  每次只最终确定接下来的 6 小时，其余时段只是暂定计划。
* 原计划 E 一直以 0:00 的解为准；后续最终购电量 M 与原计划比较：
      D_i = M_i - E_i = d_i^+ - d_i^-
      d_i^+ = max(M_i - E_i, 0)
      d_i^- = max(E_i - M_i, 0)
  调整费采用方式 A：
       k_{d,i}*M_{d,i} + 0.5*k_{d,i}*(d_{d,i}^+ + d_{d,i}^-)
* 每个阶段规划时不含紧急购电 Q；Q 在最终 M、G、P 确定后按实际负荷、实际
  光伏计算，价格为同时刻电价的 5 倍：
      Q_{d,i} = max(0, (L_actual_{d,i} + G_{d,i} - PV_actual_{d,i}
                         - ETA*P_{d,i})*DT - M_{d,i})
* 结果只统计 2025-02-01 至 2025-12-31；1 月作为预热日参与滚动。

价格口径（问题四）
==================
* 附件4的 price[d,i]（365×144）是题目给定的逐日逐时价格曲线，不再使用
  附件1的固定 144 点电价；附件1只保留典型负荷、典型光伏作为首日先验。
* 0:00 原计划、6/12/18 各调整阶段、调整费和紧急购电费均使用当天价格。

储能口径沿用 C2
===============
* G 是电网侧充电功率；P 是电池侧放电功率。
* S_i = S_{i-1} + ETA*G_i*DT - P_i*DT
* 能量平衡（规划阶段，使用预测）：
      M_i/DT + PV_forecast_i + ETA*P_i >= L_forecast_i + G_i
* 0 <= G_i, P_i <= 5000；1200 <= S_i <= 10800。

终端约束
========
默认严格 S_144 = 6000，即 `--terminal-mode equal`。也可以用
`--terminal-mode min`，改成 C2 的窗口末端下界 S_144 >= 6000。

光伏整点预报 -> 10min
====================
附件3第 k 列对应预报时刻之后的第 k 个整点。对相邻整点做分段线性插值，
负值截为 0；每个 10min 时段取区间两端插值的平均。当前整点用上一时刻的
预报作为锚点（例如 6:00 用 0:00 预报的 6:00 点）。

负荷预测方法本身沿用 C2（persistence/ma3/ma7/weekday，按过去14天MAE选择）。
默认沿用 C2 的 80% 净负荷正误差备用（`--reserve-quantile 0` 可关闭），
这样问题三与已确认的问题二策略保持同一负荷安全裕度；该备用只加到预测
负荷上，不改变阶段结构或费用公式。
"""

from __future__ import annotations

import argparse
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
from openpyxl import Workbook, load_workbook
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from C2 import (
    ATTACHMENT_DIR,
    DAYS,
    DT,
    EMERGENCY_MULTIPLIER,
    ETA,
    G_MAX,
    N,
    OUTPUT_FIRST_DAY,
    OUTPUT_LAST_DAY,
    P_MAX,
    PV_METHOD,
    SOC_INIT,
    SOC_MAX,
    SOC_MIN,
    TOL,
    _choose_method,
    _forecast,
    _forecast_reserve,
    _read_actual_series,
    _read_attachment1,
    date_label,
    interval_label,
)
from C4_Q2 import _read_attachment4_prices


BLOCK = 36                         # 6 小时 = 36 个 10min 时段
STAGE_HOURS = (0, 6, 12, 18)
PV_FORECAST_TIMES = ("0:00", "6:00", "12:00", "18:00")
PV_FORECAST_SHEET = "Sheet1"
TERMINAL_SOC = 6000.0
DEFAULT_TERMINAL_MODE = "equal"    # "equal" 为严格 6000；"min" 为 >= 6000
RESERVE_QUANTILE = 0.8             # 沿用 C2：过去14天净负荷正误差的80%分位
RESULT_PATH = Path(__file__).with_name("result4-3.xlsx")


# ---------------------------------------------------------------------------
# 附件3：四个时点的整点光伏预报
# ---------------------------------------------------------------------------
def read_pv_forecasts(path: Path | None = None) -> np.ndarray:
    """读取附件3，返回 shape (365, 4, 24) 的整点光伏预报。

    时间轴约定：
        pv_hourly[d, s, k] 对应日期 d、预报时刻 STAGE_HOURS[s] 之后
        第 k+1 个整点的光伏功率。
    """
    path = path or (ATTACHMENT_DIR / "附件3.xlsx")
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb[PV_FORECAST_SHEET]
        result = np.full((DAYS, len(PV_FORECAST_TIMES), 24), np.nan)
        seen = np.zeros((DAYS, len(PV_FORECAST_TIMES)), dtype=bool)
        current_day: int | None = None
        base = date(2025, 1, 1)

        for row in ws.iter_rows(min_row=2, values_only=True):
            if row is None:
                continue
            if row[0] not in (None, ""):
                text = str(row[0]).strip()
                day_value = datetime.strptime(text, "%Y-%m-%d").date()
                current_day = (day_value - base).days
                if not (0 <= current_day < DAYS):
                    raise ValueError(f"附件3日期越界: {row[0]}")

            if current_day is None:
                raise ValueError("附件3在首个日期之前出现数据")
            if row[1] is None:
                raise ValueError("附件3存在空的预报时刻")

            time_text = str(row[1]).strip()
            try:
                slot = PV_FORECAST_TIMES.index(time_text)
            except ValueError as exc:
                raise ValueError(f"附件3未知预报时刻: {time_text}") from exc

            values = row[2:26]
            if len(values) != 24 or any(v is None for v in values):
                raise ValueError(
                    f"附件3第 {current_day + 1} 天的 {time_text} 预报不是24个整数"
                )
            if seen[current_day, slot]:
                raise ValueError(
                    f"附件3第 {current_day + 1} 天的 {time_text} 预报重复"
                )
            result[current_day, slot] = [float(v) for v in values]
            seen[current_day, slot] = True
    finally:
        wb.close()

    if not seen.all():
        missing = int((~seen).sum())
        raise ValueError(f"附件3缺少 {missing} 个日期×时刻的预报")
    if not np.isfinite(result).all():
        raise ValueError("附件3预报中存在非数值")
    if (result < 0).any():
        raise ValueError("附件3预报中出现负值")
    return result


def _interpolate_hourly_to_10min(
    anchor_hours: np.ndarray,
    anchor_values: np.ndarray,
) -> np.ndarray:
    """把整点锚点线性插值成 144 个10min时段的平均功率。

    时段 i 覆盖 [i/6, (i+1)/6] 小时；使用两端插值的平均。
    """
    hours = np.asarray(anchor_hours, dtype=float)
    values = np.asarray(anchor_values, dtype=float)
    if hours.shape != values.shape or hours.size < 2:
        raise ValueError("整点锚点不匹配")
    if not np.all(np.diff(hours) > 0):
        raise ValueError("整点锚点必须严格递增")

    edges = np.arange(N + 1, dtype=float) / 6.0
    pv_edges = np.interp(edges, hours, values)
    pv10 = 0.5 * (pv_edges[:-1] + pv_edges[1:])
    return np.maximum(pv10, 0.0)


def build_pv10(pv_hourly: np.ndarray) -> np.ndarray:
    """生成每个预报时点的 10min 光伏预测，shape (365, 4, 144)。

    0:00 的当前整点锚点使用前一日18:00预报的第6小时点（即次日0:00）；
    6:00/12:00/18:00 使用上一预报时点对应当前整点的值。
    """
    days = pv_hourly.shape[0]
    pv10 = np.empty((days, len(STAGE_HOURS), N), dtype=float)

    for d in range(days):
        for s, start_hour in enumerate(STAGE_HOURS):
            if s == 0:
                # 0:00 本身不是附件3的0:00预报第0小时点；用前一日18:00预报
                # 对次日0:00的预测。首日之前没有预报，取0（夜间无光伏）。
                anchor = 0.0 if d == 0 else float(pv_hourly[d - 1, 3, 5])
            else:
                # 6/12/18时新预报从下一整点开始，当前整点来自上一时点预报。
                anchor = float(pv_hourly[d, s - 1, 5])

            new_values = pv_hourly[d, s, : 24 - start_hour]
            hours = np.arange(start_hour, 25, dtype=float)
            values = np.concatenate(([anchor], new_values))
            if hours.size != values.size:
                raise ValueError(
                    f"PV锚点长度不匹配: day={d}, slot={s}, "
                    f"hours={hours.size}, values={values.size}"
                )
            pv10[d, s] = _interpolate_hourly_to_10min(hours, values)

    return pv10


# ---------------------------------------------------------------------------
# 单阶段 LP
# ---------------------------------------------------------------------------
def _solve_stage(
    load_forecast: np.ndarray,
    pv_forecast: np.ndarray,
    price: np.ndarray,
    soc_start: float,
    terminal_soc: float,
    terminal_mode: str,
    e_original_block: np.ndarray | None = None,
):
    """求解一个阶段的 LP。

    e_original_block 为 None 时是 0:00 的原计划阶段：变量是 E/G/P/S；
    否则是调整阶段：变量是 M/G/P/S + 当前6小时块的 d+/d-。
    """
    n = int(load_forecast.size)
    if pv_forecast.size != n or price.size != n:
        raise ValueError("阶段输入长度不一致")
    if not (0 < n <= N):
        raise ValueError("阶段时段数不合法")

    adjust = e_original_block is not None
    block_len = int(e_original_block.size) if adjust else 0
    if adjust and (block_len <= 0 or block_len > n):
        raise ValueError("调整量变量长度不合法")

    d_offset = 4 * n
    n_vars = 4 * n + (2 * block_len if adjust else 0)
    c = np.zeros(n_vars)
    c[:n] = price
    if adjust:
        c[d_offset:d_offset + block_len] = 0.5 * price[:block_len]
        c[d_offset + block_len:d_offset + 2 * block_len] = (
            0.5 * price[:block_len]
        )

    # 功率平衡：-M/DT + G - ETA*P <= PV - L
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    b_ub: list[float] = []
    for i in range(n):
        row = i
        rows.extend([row, row, row])
        cols.extend([i, n + i, 2 * n + i])
        vals.extend([-1.0 / DT, 1.0, -ETA])
        b_ub.append(float(pv_forecast[i] - load_forecast[i]))
    a_ub = coo_matrix((vals, (rows, cols)), shape=(n, n_vars)).tocsr()

    # 储能递推：S_i - S_{i-1} - ETA*DT*G_i + DT*P_i = 0
    rows = []
    cols = []
    vals = []
    b_eq: list[float] = []
    for i in range(n):
        row = i
        rows.append(row)
        cols.append(3 * n + i)
        vals.append(1.0)
        if i > 0:
            rows.append(row)
            cols.append(3 * n + i - 1)
            vals.append(-1.0)
        rows.extend([row, row])
        cols.extend([n + i, 2 * n + i])
        vals.extend([-ETA * DT, DT])
        b_eq.append(float(soc_start) if i == 0 else 0.0)

    # 调整量：M_i - E_i = d_i^+ - d_i^-，只对当前6小时块计调整费。
    if adjust:
        for j in range(block_len):
            row = n + j
            rows.extend([row, row, row])
            cols.extend([j, d_offset + j, d_offset + block_len + j])
            vals.extend([1.0, -1.0, 1.0])
            b_eq.append(float(e_original_block[j]))

    a_eq = coo_matrix(
        (vals, (rows, cols)), shape=(n + (block_len if adjust else 0), n_vars)
    ).tocsr()

    lb = np.zeros(n_vars)
    ub = np.full(n_vars, np.inf)
    ub[n:3 * n] = min(G_MAX, P_MAX)
    lb[3 * n:4 * n] = SOC_MIN
    ub[3 * n:4 * n] = SOC_MAX

    last_s = 3 * n + (n - 1)
    if terminal_mode == "equal":
        lb[last_s] = terminal_soc
        ub[last_s] = terminal_soc
    elif terminal_mode == "min":
        lb[last_s] = terminal_soc
        ub[last_s] = SOC_MAX
    else:
        raise ValueError(f"未知 terminal_mode: {terminal_mode}")

    return linprog(
        c=c,
        A_ub=a_ub,
        b_ub=np.asarray(b_ub, dtype=float),
        A_eq=a_eq,
        b_eq=np.asarray(b_eq, dtype=float),
        bounds=list(zip(lb, ub)),
        method="highs",
        options={"disp": False},
    )


def _solve_stage_with_fallback(
    load_forecast: np.ndarray,
    pv_forecast: np.ndarray,
    price: np.ndarray,
    soc_start: float,
    terminal_soc: float,
    terminal_mode: str,
    e_original_block: np.ndarray | None,
):
    """严格等号不可行时，退回 C2 的末端下界；返回 (结果, 实际模式)。"""
    res = _solve_stage(
        load_forecast,
        pv_forecast,
        price,
        soc_start,
        terminal_soc,
        terminal_mode,
        e_original_block,
    )
    used_mode = terminal_mode
    if not res.success and terminal_mode == "equal":
        res = _solve_stage(
            load_forecast,
            pv_forecast,
            price,
            soc_start,
            terminal_soc,
            "min",
            e_original_block,
        )
        used_mode = "min"
    return res, used_mode


# ---------------------------------------------------------------------------
# 四时点滚动求解
# ---------------------------------------------------------------------------
def run_rolling(
    load_actual: np.ndarray,
    pv_actual: np.ndarray,
    pv10: np.ndarray,
    price: np.ndarray,
    typical_load: np.ndarray,
    typical_pv: np.ndarray,
    terminal_mode: str = DEFAULT_TERMINAL_MODE,
    reserve_quantile: float = RESERVE_QUANTILE,
) -> dict:
    """逐日执行 0:00/6:00/12:00/18:00 四时点滚动。"""
    days = int(load_actual.shape[0])
    if days > DAYS:
        raise ValueError(f"days={days} 超过 {DAYS}")
    if pv10.shape[0] < days or pv10.shape[1:] != (len(STAGE_HOURS), N):
        raise ValueError("pv10 形状不匹配")
    if price.shape != (days, N):
        raise ValueError(f"price 形状应为 {(days, N)}，实际 {price.shape}")

    e_plan = np.zeros((days, N))             # 0:00 原计划 E
    m_final = np.zeros((days, N))            # 最终调整后总购电量 M
    g_final = np.zeros((days, N))
    p_final = np.zeros((days, N))
    s_final = np.zeros((days, N))
    q_actual = np.zeros((days, N))

    dplus_final = np.zeros((days, N))
    dminus_final = np.zeros((days, N))

    load_forecast = np.zeros((days, N))       # 原始负荷预测（不含备用）
    reserve_plan = np.zeros((days, N))        # 历史正误差备用裕度
    pv_forecast0 = np.zeros((days, N))
    pv_forecast_final = np.zeros((days, N))
    method_load: list[str] = []

    soc_start_daily = np.zeros(days)
    relaxed_stages: list[tuple[int, int, str]] = []

    plan_cost_daily = np.zeros(days)
    adjust_cost_daily = np.zeros(days)
    emergency_cost_daily = np.zeros(days)

    soc = float(SOC_INIT)
    t0 = time.perf_counter()

    for d in range(days):
        day_price = price[d]
        # 负荷预测：沿用 C2 的方法选择；Q3 的负荷预报在当天内保持固定。
        if d == 0:
            method = "typical"
            load_fc = np.asarray(typical_load, dtype=float).copy()
        else:
            method = _choose_method(load_actual, d, typical_load)
            load_fc = _forecast(
                load_actual[:d], d, method, typical_load
            )
        load_fc_raw = load_fc.copy()
        reserve = _forecast_reserve(
            load_actual,
            pv_actual,
            d,
            method,
            PV_METHOD,
            typical_load,
            typical_pv,
            reserve_quantile,
        )
        reserve_plan[d] = reserve
        load_fc = load_fc_raw + reserve
        method_load.append(method)
        load_forecast[d] = load_fc_raw
        pv_forecast0[d] = pv10[d, 0]
        soc_start_daily[d] = soc

        # 0:00：原计划 E；只冻结 0:00--6:00。
        res, used_mode = _solve_stage_with_fallback(
            load_fc,
            pv10[d, 0],
            day_price,
            soc,
            TERMINAL_SOC,
            terminal_mode,
            None,
        )
        if not res.success:
            raise RuntimeError(f"第 {d + 1} 天 0:00 阶段 LP 无解: {res.message}")
        if used_mode != terminal_mode:
            relaxed_stages.append((d, 0, used_mode))
        x = res.x
        e_plan[d] = x[:N]
        m_final[d, :BLOCK] = x[:BLOCK]
        g_final[d, :BLOCK] = x[N:N + BLOCK]
        p_final[d, :BLOCK] = x[2 * N:2 * N + BLOCK]
        s_final[d, :BLOCK] = x[3 * N:3 * N + BLOCK]
        pv_forecast_final[d, :BLOCK] = pv10[d, 0, :BLOCK]
        soc = float(x[3 * N + BLOCK - 1])

        # 6:00、12:00、18:00：只冻结接下来的 6 小时。
        for s in range(1, len(STAGE_HOURS)):
            start = s * BLOCK
            n = N - start
            e_block = e_plan[d, start:start + BLOCK]
            res, used_mode = _solve_stage_with_fallback(
                load_fc[start:],
                pv10[d, s, start:],
                day_price[start:],
                soc,
                TERMINAL_SOC,
                terminal_mode,
                e_block,
            )
            if not res.success:
                raise RuntimeError(
                    f"第 {d + 1} 天 {STAGE_HOURS[s]}:00 阶段 LP 无解: "
                    f"{res.message}"
                )
            if used_mode != terminal_mode:
                relaxed_stages.append((d, s, used_mode))

            x = res.x
            # 当前阶段变量布局：M(n), G(n), P(n), S(n), d+(block), d-(block)
            m_final[d, start:start + BLOCK] = x[:BLOCK]
            g_final[d, start:start + BLOCK] = x[n:n + BLOCK]
            p_final[d, start:start + BLOCK] = x[2 * n:2 * n + BLOCK]
            s_final[d, start:start + BLOCK] = x[3 * n:3 * n + BLOCK]
            pv_forecast_final[d, start:start + BLOCK] = (
                pv10[d, s, start:start + BLOCK]
            )
            soc = float(x[3 * n + BLOCK - 1])

        # 按方式A计算最终差量 d+/d- 和实际紧急购电 Q。
        dplus_final[d] = np.maximum(m_final[d] - e_plan[d], 0.0)
        dminus_final[d] = np.maximum(e_plan[d] - m_final[d], 0.0)
        q_actual[d] = np.maximum(
            0.0,
            (
                load_actual[d]
                + g_final[d]
                - pv_actual[d]
                - ETA * p_final[d]
            ) * DT
            - m_final[d],
        )
        q_actual[d] = np.where(q_actual[d] < TOL, 0.0, q_actual[d])

        # 方式A：k*M + 0.5*k*(d+ + d-) + 5*k*Q
        plan_cost_daily[d] = float(np.dot(day_price, m_final[d]))
        adjust_cost_daily[d] = float(
            0.5 * np.dot(day_price, dplus_final[d] + dminus_final[d])
        )
        emergency_cost_daily[d] = float(
            EMERGENCY_MULTIPLIER * np.dot(day_price, q_actual[d])
        )

    elapsed = time.perf_counter() - t0

    return {
        "days": days,
        "terminal_mode": terminal_mode,
        "relaxed_stages": relaxed_stages,
        "E": e_plan,
        "M": m_final,
        "G": g_final,
        "P": p_final,
        "S": s_final,
        "Q": q_actual,
        "dplus": dplus_final,
        "dminus": dminus_final,
        "price": price,
        "load_actual": load_actual,
        "pv_actual": pv_actual,
        "load_forecast": load_forecast,
        "reserve": reserve_plan,
        "reserve_quantile": reserve_quantile,
        "pv_forecast0": pv_forecast0,
        "pv_forecast_final": pv_forecast_final,
        "method_load": method_load,
        "soc_start_daily": soc_start_daily,
        "plan_cost_daily": plan_cost_daily,
        "adjust_cost_daily": adjust_cost_daily,
        "emergency_cost_daily": emergency_cost_daily,
        "total_cost_daily": (
            plan_cost_daily + adjust_cost_daily + emergency_cost_daily
        ),
        "elapsed": elapsed,
    }


# ---------------------------------------------------------------------------
# 结果校验
# ---------------------------------------------------------------------------
def audit_model(model: dict) -> None:
    """检查约束、方式A公式和关键守恒关系。"""
    days = model["days"]
    for name in ("E", "M", "G", "P", "S", "Q", "dplus", "dminus"):
        if model[name].shape != (days, N):
            raise AssertionError(f"{name} 形状错误")

    if (model["E"] < -TOL).any() or (model["M"] < -TOL).any():
        raise AssertionError("购电量出现负值")
    if (model["G"] < -TOL).any() or (model["G"] > G_MAX + TOL).any():
        raise AssertionError("充电功率越界")
    if (model["P"] < -TOL).any() or (model["P"] > P_MAX + TOL).any():
        raise AssertionError("放电功率越界")
    if (model["S"] < SOC_MIN - TOL).any() or (model["S"] > SOC_MAX + TOL).any():
        raise AssertionError("储电量越界")

    if (model["dplus"] < -TOL).any() or (model["dminus"] < -TOL).any():
        raise AssertionError("调整量为负")
    if np.any((model["dplus"] > TOL) & (model["dminus"] > TOL)):
        raise AssertionError("d+ 与 d- 同时为正")
    if np.max(np.abs(model["M"] - model["E"] - model["dplus"] + model["dminus"])) > 1e-4:
        raise AssertionError("调整量定义不成立")

    # 最终 SOC 递推
    for d in range(days):
        s_prev = model["soc_start_daily"][d]
        for i in range(N):
            s_prev = (
                s_prev
                + ETA * model["G"][d, i] * DT
                - model["P"][d, i] * DT
            )
            if abs(s_prev - model["S"][d, i]) > 2e-4:
                raise AssertionError(f"第 {d + 1} 天 SOC 递推不一致 i={i}")

    # 末端约束：严格模式要求全部为 6000；发生放宽时只要求 >= 6000。
    relaxed = bool(model["relaxed_stages"])
    if model["terminal_mode"] == "equal" and not relaxed:
        if np.max(np.abs(model["S"][:, -1] - TERMINAL_SOC)) > 1e-4:
            raise AssertionError("严格末端 SOC 不等于 6000")
    if np.min(model["S"][:, -1]) < TERMINAL_SOC - TOL:
        raise AssertionError("末端 SOC 低于下界")

    # 方式A费用
    expected = (
        model["plan_cost_daily"]
        + model["adjust_cost_daily"]
        + model["emergency_cost_daily"]
    )
    if np.max(np.abs(expected - model["total_cost_daily"])) > 1e-4:
        raise AssertionError("费用汇总不闭合")

    # Q 的实际缺口定义
    q_check = np.maximum(
        0.0,
        (
            model["load_actual"]
            + model["G"]
            - model["pv_actual"]
            - ETA * model["P"]
        ) * DT
        - model["M"],
    )
    if np.max(np.abs(q_check - model["Q"])) > 2e-4:
        raise AssertionError("紧急购电量定义不成立")


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def _window_stats(model: dict, lo: int, hi: int) -> dict:
    hi = min(hi, model["days"])
    if hi <= lo:
        return {}
    sl = slice(lo, hi)
    e = model["E"][sl]
    m = model["M"][sl]
    q = model["Q"][sl]
    dplus = model["dplus"][sl]
    dminus = model["dminus"][sl]

    plan_cost = float(model["plan_cost_daily"][sl].sum())
    adjust_cost = float(model["adjust_cost_daily"][sl].sum())
    emergency_cost = float(model["emergency_cost_daily"][sl].sum())
    return {
        "days": hi - lo,
        "E_energy": float(e.sum()),
        "M_energy": float(m.sum()),
        "Q_energy": float(q.sum()),
        "up_energy": float(dplus.sum()),
        "down_energy": float(dminus.sum()),
        "E_cost": float((model["price"][sl] * e).sum()),
        "M_cost": plan_cost,
        "adjust_cost": adjust_cost,
        "Q_cost": emergency_cost,
        "total_cost": plan_cost + adjust_cost + emergency_cost,
        "Q_intervals": int((q > TOL).sum()),
        "Q_days": int(np.any(q > TOL, axis=1).sum()),
        "adjusted_intervals": int(((dplus > TOL) | (dminus > TOL)).sum()),
        "adjusted_days": int(
            np.any((dplus > TOL) | (dminus > TOL), axis=1).sum()
        ),
        "soc_min": float(model["S"][sl].min()),
        "soc_max": float(model["S"][sl].max()),
        "soc_end": float(model["S"][sl][-1, -1]),
        "load_mae": float(
            np.mean(
                np.abs(model["load_forecast"][sl] - model["load_actual"][sl])
            )
        ),
        "pv0_mae": float(
            np.mean(
                np.abs(model["pv_forecast0"][sl] - model["pv_actual"][sl])
            )
        ),
        "pv_final_mae": float(
            np.mean(
                np.abs(
                    model["pv_forecast_final"][sl]
                    - model["pv_actual"][sl]
                )
            )
        ),
    }


def _print_stats(title: str, st: dict) -> None:
    if not st:
        return
    print(f"\n[{title}]")
    print(f"天数: {st['days']}")
    print(f"原计划购电量 E:       {st['E_energy']:,.4f} kWh")
    print(f"最终调整购电量 M:     {st['M_energy']:,.4f} kWh")
    print(f"  其中上调 d+:        {st['up_energy']:,.4f} kWh")
    print(f"  其中下调 d-:        {st['down_energy']:,.4f} kWh")
    print(f"原计划电价费用 sum kE: {st['E_cost']:,.4f} 元")
    print(f"最终购电费 sum kM:     {st['M_cost']:,.4f} 元")
    print(f"调整费 0.5k(d++d-):    {st['adjust_cost']:,.4f} 元")
    print(f"紧急购电量 Q:          {st['Q_energy']:,.4f} kWh")
    print(f"紧急购电费 5kQ:        {st['Q_cost']:,.4f} 元")
    print(f"总费用 A:              {st['total_cost']:,.4f} 元")
    print(f"发生调整的时段/天数:   {st['adjusted_intervals']} / {st['adjusted_days']}")
    print(f"发生紧急购电的时段/天数:{st['Q_intervals']} / {st['Q_days']}")
    print(f"储电量范围:            {st['soc_min']:,.4f} ~ {st['soc_max']:,.4f} kWh")
    print(f"期末储电量:            {st['soc_end']:,.4f} kWh")
    print(
        f"预测MAE: 负荷 {st['load_mae']:.4f} kW，"
        f"0:00-PV {st['pv0_mae']:.4f} kW，"
        f"滚动最终-PV {st['pv_final_mae']:.4f} kW"
    )


def report(model: dict) -> None:
    print("=" * 74)
    print("问题四-问题三：逐日逐时电价 + 0/6/12/18 四时点滚动修正 + 方式A结算")
    print("=" * 74)
    print(
        f"电价: 附件4逐日逐时价格，范围 {float(model['price'].min()):.4f} ~ "
        f"{float(model['price'].max()):.4f} 元/kWh，均值 {float(model['price'].mean()):.4f}"
    )
    print(f"求解天数: {model['days']}（1月预热，结果区间 2025-02-01 至 2025-12-31）")
    print(f"终端模式: {model['terminal_mode']}；终端目标/下界 {TERMINAL_SOC:,.0f} kWh")
    print(
        f"负荷备用: 历史正误差 {model['reserve_quantile']:.0%} 分位，"
        f"均值 {float(model['reserve'].mean()):,.4f} kW，"
        f"最大 {float(model['reserve'].max()):,.4f} kW"
    )
    print(f"求解耗时: {model['elapsed']:.2f} s")
    if model["relaxed_stages"]:
        print(
            f"严格末端等号不可行而退回 >= 的 (日,阶段) 数: "
            f"{len(model['relaxed_stages'])}"
        )
        print(f"首批: {model['relaxed_stages'][:5]}")
    else:
        print("未发生末端放宽")

    lo = min(OUTPUT_FIRST_DAY, model["days"])
    hi = min(OUTPUT_LAST_DAY, model["days"])
    _print_stats("输出区间 2025-02-01 至 2025-12-31", _window_stats(model, lo, hi))
    _print_stats("全年区间（含1月预热）", _window_stats(model, 0, model["days"]))

    print("\n负荷预测方法使用次数（全部求解日）:")
    for method in ("persistence", "ma3", "ma7", "weekday", "typical"):
        n = model["method_load"].count(method)
        if n:
            print(f"  {method:<12} {n:>4} 天")
    print("\n结算口径: 总费用 = sum[k_{d,i}*M + 0.5*k_{d,i}*(d+ + d-) + 5*k_{d,i}*Q]")
    print("说明: 原计划 E 仅作为调整费基准；实际购电费用按最终 M 结算。")
    print("说明: Q 为最终 M/G/P 执行后的实际缺口，不进入阶段规划LP。")


# ---------------------------------------------------------------------------
# Excel 输出
# ---------------------------------------------------------------------------
def export_result(path: Path, model: dict) -> None:
    """导出问题四-问题三的完整结果（长表，日期×144时段）。"""
    wb = Workbook(write_only=True)

    ws_plan = wb.create_sheet("计划购电量")
    ws_plan.append(["日期", "时段", "计划购电量/kWh", "电价/(元/kWh)", "计划购电费/元"])

    ws_adjust = wb.create_sheet("调整购电量")
    ws_adjust.append(
        [
            "日期",
            "时段",
            "最终调整购电量M/kWh",
            "原计划E/kWh",
            "差值D=M-E/kWh",
            "上调d+/kWh",
            "下调d-/kWh",
            "电价/(元/kWh)",
            "调整费/元",
        ]
    )

    header_soc = ["日期", "0:00储电量/kWh"]
    for k in range(6):
        header_soc += [
            f"{k * 4:02d}:00-{(k + 1) * 4:02d}:00充电量/kWh",
            f"{k * 4:02d}:00-{(k + 1) * 4:02d}:00放电量/kWh",
        ]
    header_soc.append("24:00储电量/kWh")
    ws_soc = wb.create_sheet("充放电量")
    ws_soc.append(header_soc)

    ws_emergency = wb.create_sheet("紧急购电量")
    ws_emergency.append(["日期", "紧急购电时间段", "紧急购电量/kWh"])

    ws_daily = wb.create_sheet("日汇总")
    ws_daily.append(
        [
            "日期",
            "计划购电量E/kWh",
            "最终调整购电量M/kWh",
            "上调d+/kWh",
            "下调d-/kWh",
            "紧急购电量Q/kWh",
            "计划购电费/kE/元",
            "最终购电费/kM/元",
            "调整费/元",
            "紧急购电费/元",
            "总费用/元",
            "24:00储电量/kWh",
        ]
    )

    ws_error = wb.create_sheet("预测误差")
    ws_error.append(
        ["日期", "负荷MAE/kW", "0:00-PV MAE/kW", "滚动最终-PV MAE/kW"]
    )

    days = model["days"]
    lo = min(OUTPUT_FIRST_DAY, days)
    hi = min(OUTPUT_LAST_DAY, days)
    for d in range(lo, hi):
        dstr = date_label(d)
        price_day = model["price"][d]

        for i in range(N):
            e = float(model["E"][d, i])
            k = float(price_day[i])
            ws_plan.append(
                [
                    dstr,
                    interval_label(i),
                    round(e, 6),
                    round(k, 6),
                    round(e * k, 6),
                ]
            )

        for i in range(N):
            e = float(model["E"][d, i])
            m = float(model["M"][d, i])
            dp = float(model["dplus"][d, i])
            dm = float(model["dminus"][d, i])
            k = float(price_day[i])
            ws_adjust.append(
                [
                    dstr,
                    interval_label(i),
                    round(m, 6),
                    round(e, 6),
                    round(m - e, 6),
                    round(dp, 6),
                    round(dm, 6),
                    round(k, 6),
                    round(0.5 * k * (dp + dm), 6),
                ]
            )

        row_soc = [dstr, round(float(model["soc_start_daily"][d]), 6)]
        for k in range(6):
            sl = slice(k * 24, (k + 1) * 24)
            row_soc += [
                round(float(model["G"][d, sl].sum() * DT), 6),
                round(float(ETA * model["P"][d, sl].sum() * DT), 6),
            ]
        row_soc.append(round(float(model["S"][d, -1]), 6))
        ws_soc.append(row_soc)

        for i in range(N):
            if model["Q"][d, i] > TOL:
                ws_emergency.append(
                    [
                        dstr,
                        interval_label(i),
                        round(float(model["Q"][d, i]), 6),
                    ]
                )

        e_cost = float(np.dot(price_day, model["E"][d]))
        ws_daily.append(
            [
                dstr,
                round(float(model["E"][d].sum()), 6),
                round(float(model["M"][d].sum()), 6),
                round(float(model["dplus"][d].sum()), 6),
                round(float(model["dminus"][d].sum()), 6),
                round(float(model["Q"][d].sum()), 6),
                round(e_cost, 6),
                round(float(model["plan_cost_daily"][d]), 6),
                round(float(model["adjust_cost_daily"][d]), 6),
                round(float(model["emergency_cost_daily"][d]), 6),
                round(
                    float(
                        model["plan_cost_daily"][d]
                        + model["adjust_cost_daily"][d]
                        + model["emergency_cost_daily"][d]
                    ),
                    6,
                ),
                round(float(model["S"][d, -1]), 6),
            ]
        )

        ws_error.append(
            [
                dstr,
                round(
                    float(
                        np.mean(
                            np.abs(
                                model["load_forecast"][d]
                                - model["load_actual"][d]
                            )
                        )
                    ),
                    6,
                ),
                round(
                    float(
                        np.mean(
                            np.abs(
                                model["pv_forecast0"][d]
                                - model["pv_actual"][d]
                            )
                        )
                    ),
                    6,
                ),
                round(
                    float(
                        np.mean(
                            np.abs(
                                model["pv_forecast_final"][d]
                                - model["pv_actual"][d]
                            )
                        )
                    ),
                    6,
                ),
            ]
        )

    ws_info = wb.create_sheet("模型说明")
    if hi > lo:
        sl = slice(lo, hi)
        e_cost = float((model["price"][sl] * model["E"][sl]).sum())
        plan_cost = float(model["plan_cost_daily"][sl].sum())
        adjust_cost = float(model["adjust_cost_daily"][sl].sum())
        q_cost = float(model["emergency_cost_daily"][sl].sum())
        total_cost = plan_cost + adjust_cost + q_cost
        info = [
            ["项目", "取值/说明"],
            ["模型", "问题四-问题三：逐日逐时电价 + 0/6/12/18 四时点滚动 + 方式A"],
            ["电价数据", "附件4逐日逐时价格（365×144），视为给定的价格曲线"],
            ["计划", "0:00 用当日 0:00 PV 预报求原计划 E；6/12/18 用新 PV 预报重新优化，只冻结下一 6h"],
            ["调整购电量", "最终调整购电量 M；D=M-E=d+-d-，d+=max(M-E,0)，d-=max(E-M,0)"],
            ["结算", "sum[k*M + 0.5*k*(d+ + d-) + 5*k*Q]"],
            ["紧急购电", "Q 为最终 M/G/P 执行后的实际缺口，按同时刻价格 5 倍计费；不进入阶段规划 LP"],
            ["终端模式", model["terminal_mode"]],
            ["备用裕度", f"历史净负荷正误差的 {model['reserve_quantile']:.0%} 分位"],
            ["统计区间", "2025-02-01 至 2025-12-31（1月仅作预热）"],
            ["输出区间原计划购电费/kE", f"{e_cost:.4f} 元"],
            ["输出区间最终购电费/kM", f"{plan_cost:.4f} 元"],
            ["输出区间调整费", f"{adjust_cost:.4f} 元"],
            ["输出区间紧急购电费", f"{q_cost:.4f} 元"],
            ["输出区间总费用", f"{total_cost:.4f} 元"],
        ]
    else:
        info = [["项目", "取值/说明"], ["模型", "问题四-问题三"]]
    for row in info:
        ws_info.append(row)

    wb.save(path)
    print(f"\n结果已写入: {path}")


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="问题四-问题三：逐日逐时电价下的四时点滚动修正与方式A费用结算"
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DAYS,
        help="只使用前 N 天（默认 365，仅用于调试）",
    )
    parser.add_argument(
        "--terminal-mode",
        choices=("equal", "min"),
        default=DEFAULT_TERMINAL_MODE,
        help="equal: S_144=6000；min: S_144>=6000（C2口径）",
    )
    parser.add_argument(
        "--reserve-quantile",
        type=float,
        default=RESERVE_QUANTILE,
        help="历史净负荷正误差备用分位数，0~1；默认0.8（沿用C2），0为关闭",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULT_PATH,
        help="结果 xlsx 输出路径（默认 result4-3.xlsx）",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="只计算并打印汇总，不写 Excel（调试用）",
    )
    args = parser.parse_args(argv)
    if not (1 <= args.days <= DAYS):
        parser.error(f"--days 必须在 1~{DAYS} 之间")
    if not (0.0 <= args.reserve_quantile <= 1.0):
        parser.error("--reserve-quantile 必须在 0~1 之间")

    _, typical_load, typical_pv = _read_attachment1()
    price = _read_attachment4_prices()
    load_actual, pv_actual = _read_actual_series()
    pv_hourly = read_pv_forecasts()
    pv10 = build_pv10(pv_hourly)

    model = run_rolling(
        load_actual[:args.days],
        pv_actual[:args.days],
        pv10[:args.days],
        price[:args.days],
        typical_load,
        typical_pv,
        terminal_mode=args.terminal_mode,
        reserve_quantile=args.reserve_quantile,
    )
    audit_model(model)
    report(model)
    print("\n模型校验通过。")
    if not args.no_export:
        export_result(args.output, model)


if __name__ == "__main__":
    main()
