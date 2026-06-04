#!/usr/bin/env python3
"""
EMA(3,10)+4h实时趋势过滤 回测脚本
完全可复现版本 — 刘刚(火币) × AI 2026-06-04
"""

import pandas as pd
import numpy as np
import sys
import os

# ═════════════════════════════════════════
# 参数
# ═════════════════════════════════════════
FEE = 0.06          # 双边手续费(%)
ALPHA = 2/21        # EMA20实时价更新系数

CONFIG = {
    'BTC': {'f5': 'btc_futures_5m.pkl', 'f1': 'btc_futures_1m.pkl', 'f4': 'btc_4h.pkl', 'days': 346},
    'ZEC': {'f5': 'zec_5m.pkl', 'f1': 'zec_1m.pkl', 'f4': 'zec_4h.pkl', 'days': 346},
    'NEAR': {'f5': 'near_5m.pkl', 'f1': 'near_1m.pkl', 'f4': 'near_4h.pkl', 'days': 346},
    'WLD': {'f5': 'wld_5m.pkl', 'f1': 'wld_1m.pkl', 'f4': 'wld_4h.pkl', 'days': 346},
    'ENA': {'f5': 'ena_5m.pkl', 'f1': 'ena_1m.pkl', 'f4': 'ena_4h.pkl', 'days': 103},
    'XLM': {'f5': 'xlm_5m.pkl', 'f1': 'xlm_1m.pkl', 'f4': 'xlm_4h.pkl', 'days': 103},
}


def ewm(arr, span):
    """EMA with adjust=True (zero lookahead)"""
    return pd.Series(arr).ewm(span=span, adjust=True).mean().values


def load_data(datadir, cfg):
    """加载5m/1m/4h K线"""
    d5 = pd.read_pickle(os.path.join(datadir, cfg['f5']))
    d1 = pd.read_pickle(os.path.join(datadir, cfg['f1']))
    d4 = pd.read_pickle(os.path.join(datadir, cfg['f4']))
    return d5, d1, d4


def backtest_coin(label, d5, d1, d4, days, tp, sl):
    """单品种单参数回测，返回trades列表和月度统计"""
    t5 = d5['t'].values
    t1 = d1['t'].values
    t4 = d4['t'].values
    n5, n1, n4 = len(d5), len(d1), len(d4)

    # ── 1m入场映射 ──
    mp = [None] * n5
    j = 0
    for i in range(n5):
        close_ts = t5[i] + 5 * 60000
        while j < n1 and t1[j] < close_ts:
            j += 1
        mp[i] = j if j < n1 else None

    # ── 4h EMA20 ──
    c4 = d4['c'].values
    ema4h = ewm(c4, 20)

    # ── 5m EMA3/10 ──
    c5 = d5['c'].values
    ef = ewm(c5, 3)
    es = ewm(c5, 10)

    # ── 信号: 金叉/死叉 ──
    ef_prev = pd.Series(ef).shift(1).values
    es_prev = pd.Series(es).shift(1).values
    golden = (ef > es) & (ef_prev <= es_prev)
    dead = (ef < es) & (ef_prev >= es_prev)

    o1 = d1['o'].values
    h1 = d1['h'].values
    l1 = d1['l'].values

    # ── 窗口 ──
    start_ts = t1.max() - days * 86400000
    si5 = np.argmax(t5 >= start_ts)

    trades = []
    passes = {'long_ok': 0, 'long_skip': 0, 'short_ok': 0, 'short_skip': 0}

    for i5 in range(si5, n5):
        is_long = golden[i5]
        is_short = dead[i5]
        if not (is_long or is_short):
            continue

        # ── 4h趋势判定 ──
        bar_close = t5[i5] + 5 * 60000
        h4_idx = np.searchsorted(t4, bar_close) - 1
        if h4_idx < 1 or h4_idx >= n4:
            continue

        if t4[h4_idx] + 4 * 3600000 > bar_close:
            # 场景B: 4h未闭K → 实时价判定
            # trend_up = 5m收盘价 > 前闭K4h_EMA20
            prev_ema = ema4h[h4_idx - 1]
            trend_up = c5[i5] > prev_ema
        else:
            # 场景A: 4h已闭K → 标准方向
            trend_up = ema4h[h4_idx] > ema4h[h4_idx - 1]

        # ── 过滤 ──
        if is_long and trend_up:
            passes['long_ok'] += 1
        elif is_long and not trend_up:
            passes['long_skip'] += 1
            continue

        if is_short and not trend_up:
            passes['short_ok'] += 1
        elif is_short and trend_up:
            passes['short_skip'] += 1
            continue

        # ── 入场 ──
        j1 = mp[i5]
        if j1 is None or j1 >= n1:
            continue
        entry = float(o1[j1])

        # ── TP/SL追踪 (SL优先) ──
        if is_long:
            tp_price = entry * (1 + tp / 100)
            sl_price = entry * (1 - sl / 100)
            for bar in range(200):
                jj = j1 + bar
                if jj >= n1:
                    break
                if l1[jj] <= sl_price:
                    trades.append({
                        'dt': pd.to_datetime(t5[i5], unit='ms'),
                        'dir': 'LONG',
                        'pnl': -(sl + FEE),
                        'bars': bar + 1
                    })
                    break
                if h1[jj] >= tp_price:
                    trades.append({
                        'dt': pd.to_datetime(t5[i5], unit='ms'),
                        'dir': 'LONG',
                        'pnl': tp - FEE,
                        'bars': bar + 1
                    })
                    break
        else:
            tp_price = entry * (1 - tp / 100)
            sl_price = entry * (1 + sl / 100)
            for bar in range(200):
                jj = j1 + bar
                if jj >= n1:
                    break
                if h1[jj] >= sl_price:
                    trades.append({
                        'dt': pd.to_datetime(t5[i5], unit='ms'),
                        'dir': 'SHORT',
                        'pnl': -(sl + FEE),
                        'bars': bar + 1
                    })
                    break
                if l1[jj] <= tp_price:
                    trades.append({
                        'dt': pd.to_datetime(t5[i5], unit='ms'),
                        'dir': 'SHORT',
                        'pnl': tp - FEE,
                        'bars': bar + 1
                    })
                    break

    # ── 统计 ──
    trades.sort(key=lambda x: x['dt'])
    t = len(trades)
    w = sum(1 for x in trades if x['pnl'] > 0)
    c = sum(x['pnl'] for x in trades)
    wr = w / t * 100 if t else 0

    # ── 月度 ──
    monthly = {}
    for x in trades:
        m = x['dt'].strftime('%Y-%m')
        monthly.setdefault(m, {'win': 0, 'loss': 0, 'pnl': 0.0})
        if x['pnl'] > 0:
            monthly[m]['win'] += 1
        else:
            monthly[m]['loss'] += 1
        monthly[m]['pnl'] += x['pnl']

    # ── 回撤 ──
    cum = 0.0
    cm = 0.0
    dd = 0.0
    for x in trades:
        cum += x['pnl']
        cm = max(cm, cum)
        dd = min(dd, cum - cm)

    # ── 连败 ──
    ml = 0
    cur = 0
    for x in trades:
        if x['pnl'] < 0:
            cur += 1
            ml = max(ml, cur)
        else:
            cur = 0

    # ── 方向 ──
    l_t = sum(1 for x in trades if x['dir'] == 'LONG')
    s_t = sum(1 for x in trades if x['dir'] == 'SHORT')
    l_w = sum(1 for x in trades if x['dir'] == 'LONG' and x['pnl'] > 0)
    s_w = sum(1 for x in trades if x['dir'] == 'SHORT' and x['pnl'] > 0)

    neg = sum(1 for m in monthly if monthly[m]['pnl'] < 0)

    dt_start = pd.to_datetime(t5[si5], unit='ms')
    dt_end = pd.to_datetime(t1.max(), unit='ms')
    ad = (dt_end - dt_start).days

    return {
        'label': label, 'tp': tp, 'sl': sl, 'days': ad,
        'total': t, 'wr': wr, 'pnl': c, 'dd': dd,
        'consec': ml, 'monthly_avg': t / ad * 30 if ad else 0,
        'neg_months': neg,
        'long_t': l_t, 'long_wr': l_w / l_t * 100 if l_t else 0,
        'short_t': s_t, 'short_wr': s_w / s_t * 100 if s_t else 0,
        'monthly': monthly,
        'passes': passes,
        'start': dt_start.strftime('%Y-%m-%d'),
        'end': dt_end.strftime('%Y-%m-%d'),
    }


def main():
    datadir = sys.argv[1] if len(sys.argv) > 1 else 'data'
    coins = sys.argv[2:] if len(sys.argv) > 2 else ['BTC', 'ZEC', 'NEAR', 'WLD', 'ENA', 'XLM']

    for tp, sl in [(1.00, 2.00), (2.00, 4.00)]:
        print("\n" + "=" * 70)
        print("TP=%.2f%% SL=%.2f%% FEE=%.2f%%" % (tp, sl, FEE))
        print("=" * 70)

        for label in coins:
            cfg = CONFIG[label]
            d5, d1, d4 = load_data(datadir, cfg)
            r = backtest_coin(label, d5, d1, d4, cfg['days'], tp, sl)

            print("\n%s | %dd | %s ~ %s" % (label, r['days'], r['start'], r['end']))
            print("信号: 做多通过:%d 拦截:%d | 做空通过:%d 拦截:%d | 通过率:%.1f%%" % (
                r['passes']['long_ok'], r['passes']['long_skip'],
                r['passes']['short_ok'], r['passes']['short_skip'],
                (r['passes']['long_ok'] + r['passes']['short_ok']) /
                (r['passes']['long_ok'] + r['passes']['long_skip'] +
                 r['passes']['short_ok'] + r['passes']['short_skip']) * 100
            ))
            print("交易: %d笔 WR=%.1f%% PnL=%+.1f%% DD=%.1f%% 连败%d 月%d笔 亏损月:%d" % (
                r['total'], r['wr'], r['pnl'], r['dd'], r['consec'],
                round(r['monthly_avg']), r['neg_months']
            ))
            print("做多:%d WR=%.1f%% | 做空:%d WR=%.1f%%" % (
                r['long_t'], r['long_wr'], r['short_t'], r['short_wr']
            ))

            # 月度明细
            monthly = r['monthly']
            print("  月份       笔   胜  负  WR      PnL")
            for m in sorted(monthly.keys()):
                d = monthly[m]
                tot = d['win'] + d['loss']
                print("  %s  %4d  %3d %3d  %.1f%%  %+7.1f%%" % (
                    m, tot, d['win'], d['loss'],
                    d['win'] / tot * 100, d['pnl']
                ))
            worst = min(monthly.keys(), key=lambda m: monthly[m]['pnl'])
            best = max(monthly.keys(), key=lambda m: monthly[m]['pnl'])
            print("  最佳:%s %+.1f%%  最差:%s %+.1f%%" % (
                best, monthly[best]['pnl'], worst, monthly[worst]['pnl']
            ))


if __name__ == '__main__':
    main()
