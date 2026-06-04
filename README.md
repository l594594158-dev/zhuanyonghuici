# EMA(3,10)+4h实时趋势过滤 量化回测

## 策略概要

| 要素 | 内容 |
|------|------|
| 信号 | 5m K线 EMA3/10 金叉/死叉 |
| 趋势过滤 | 4h EMA20 实时价方向 |
| 入场 | 5m闭K后第1根1m开盘价 |
| 出场 | 不限时追踪到TP/SL命中 |
| 费用 | 0.06% 双边 |

## 用法

```bash
pip install pandas numpy
python3 backtest.py <data目录> BTC ZEC NEAR WLD ENA XLM
```

## 数据格式

需要三个pickle文件（来自 Binance fapi）:
- `{coin}_5m.pkl` — columns: t, o, h, l, c, v
- `{coin}_1m.pkl` — columns: t, o, h, l, c, v
- `{coin}_4h.pkl` — columns: t, o, h, l, c, v

## 核心逻辑

```
做多 = 金叉(EMA3↑EMA10) + 5m收盘价 > 前闭K4h EMA20
做空 = 死叉(EMA3↓EMA10) + 5m收盘价 < 前闭K4h EMA20
```

## 输出

每品种输出: 总笔数、WR、PnL、最大回撤、最大连败、月度分布
